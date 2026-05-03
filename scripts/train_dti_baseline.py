"""
Train a DTI baseline on DrugBank with 5-fold cross-validation.

Default design:
- Drug encoder: Morgan fingerprint
- Protein encoder: integer amino-acid tokens
- Model: learned protein embedding + multi-kernel 1D CNN + drug MLP branch
- Evaluation: fold-local train/val/test with automatic internal validation fallback

This script is intended to be run from the repository root:

    conda activate xmda
    python scripts/train_dti_baseline.py --output-dir outputs/drugbank_dti_cv
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


SCRIPT_DIR = Path(__file__).resolve().parent


def find_project_root(start_dir: Path) -> Path:
    """
    Resolve project root by searching upward for `.agents/skills`.
    This avoids hard-coding directory depth assumptions.
    """
    for candidate in [start_dir, *start_dir.parents]:
        if (candidate / ".agents" / "skills").exists():
            return candidate
    raise FileNotFoundError(
        f"Unable to locate project root from {start_dir}. Expected a parent containing '.agents/skills'."
    )


ROOT_DIR = find_project_root(SCRIPT_DIR)
DTI_SCRIPT_DIR = ROOT_DIR / ".agents" / "skills" / "dti-prediction" / "scripts"
DATASET_SCRIPT_DIR = ROOT_DIR / ".agents" / "skills" / "dataloader-datasets" / "scripts"

for import_path in [DTI_SCRIPT_DIR, DATASET_SCRIPT_DIR]:
    import_path_str = str(import_path)
    if import_path_str not in sys.path:
        sys.path.insert(0, import_path_str)

from drug_encoders import encode_drug_morgan  # noqa: E402
from load_cv_folds import cross_validation_split, load_all_folds  # noqa: E402
from training_template import DTITrainer  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("drugbank_dti_cv")


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: idx + 1 for idx, aa in enumerate(AA_ALPHABET)}
PAD_TOKEN_ID = 0


class DrugProteinEmbeddingCNN(nn.Module):
    """
    Sequence-aware DTI classifier with a compact protein embedding branch.

    Compared with full one-hot protein tensors kept in memory, integer tokens plus
    a learned embedding are much lighter for repeated DrugBank cross-validation.
    """

    def __init__(
        self,
        drug_dim: int,
        protein_vocab_size: int,
        protein_embedding_dim: int = 32,
        drug_hidden_dim: int = 256,
        protein_channels: int = 128,
        fusion_hidden_dim: int = 256,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.protein_embedding = nn.Embedding(
            num_embeddings=protein_vocab_size,
            embedding_dim=protein_embedding_dim,
            padding_idx=PAD_TOKEN_ID,
        )
        self.protein_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=protein_embedding_dim,
                    out_channels=protein_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                )
                for kernel_size in kernel_sizes
            ]
        )

        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, drug_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(drug_hidden_dim, drug_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        protein_output_dim = protein_channels * len(kernel_sizes)
        self.fusion = nn.Sequential(
            nn.Linear(drug_hidden_dim + protein_output_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, drug: torch.Tensor, protein_tokens: torch.Tensor) -> torch.Tensor:
        drug_emb = self.drug_encoder(drug)
        protein_emb = self.protein_embedding(protein_tokens).transpose(1, 2)

        conv_outputs = []
        for conv_layer in self.protein_convs:
            conv_output = torch.relu(conv_layer(protein_emb))
            pooled = torch.amax(conv_output, dim=-1)
            conv_outputs.append(pooled)

        protein_repr = torch.cat(conv_outputs, dim=1)
        fused = torch.cat([drug_emb, protein_repr], dim=1)
        return self.fusion(fused)


def parse_hidden_kernels(raw_value: str) -> tuple[int, ...]:
    kernel_sizes = tuple(int(item.strip()) for item in raw_value.split(",") if item.strip())
    if not kernel_sizes:
        raise ValueError("kernel_sizes must contain at least one integer.")
    if any(kernel_size < 1 for kernel_size in kernel_sizes):
        raise ValueError(f"kernel_sizes must be positive, got {kernel_sizes}")
    return kernel_sizes


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(device_arg: str | None, force_cpu: bool) -> str:
    if force_cpu:
        return "cpu"

    if device_arg:
        if device_arg.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device_arg}' but CUDA is not available.")
        return device_arg

    return "cuda" if torch.cuda.is_available() else "cpu"


def ensure_required_columns(frame, split_name: str) -> None:
    required_columns = ["SMILES", "Target Sequence", "Label"]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{split_name} is missing required columns: {missing}")


def encode_protein_tokens(sequences: list[str], max_length: int) -> np.ndarray:
    encoded = np.full((len(sequences), max_length), PAD_TOKEN_ID, dtype=np.int64)
    for row_idx, raw_sequence in enumerate(sequences):
        sequence = str(raw_sequence).upper()[:max_length]
        for col_idx, amino_acid in enumerate(sequence):
            encoded[row_idx, col_idx] = AA_TO_INDEX.get(amino_acid, PAD_TOKEN_ID)
    return encoded


def encode_drug_and_protein_features(
    smiles: list[str],
    sequences: list[str],
    drug_bits: int,
    protein_max_length: int,
    drug_radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    drug_features = encode_drug_morgan(
        smiles,
        radius=drug_radius,
        n_bits=drug_bits,
    ).astype(np.float32)
    protein_tokens = encode_protein_tokens(sequences, max_length=protein_max_length)
    return drug_features, protein_tokens


def build_loader(
    drug_features: np.ndarray,
    protein_tokens: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(drug_features).float(),
        torch.from_numpy(protein_tokens).long(),
        torch.from_numpy(labels.astype(np.float32)).reshape(-1, 1),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(sub_value) for key, sub_value in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def save_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(json_ready(data), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def summarize_metric(values: list[float | None]) -> dict[str, Any]:
    valid_values = [float(value) for value in values if value is not None]
    if not valid_values:
        return {"mean": None, "std": None, "n_valid": 0}
    if len(valid_values) == 1:
        return {"mean": valid_values[0], "std": 0.0, "n_valid": 1}
    return {
        "mean": float(np.mean(valid_values)),
        "std": float(np.std(valid_values, ddof=1)),
        "n_valid": int(len(valid_values)),
    }


def summarize_fold_results(fold_results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics_to_summarize = ["loss", "auroc", "auprc", "accuracy", "precision", "recall", "f1"]
    summary: dict[str, Any] = {}

    for split_name in ["val_metrics", "test_metrics"]:
        split_summary = {}
        for metric_name in metrics_to_summarize:
            split_summary[metric_name] = summarize_metric(
                [fold_result[split_name].get(metric_name) for fold_result in fold_results]
            )
        summary[split_name] = split_summary

    return summary


def build_model(args: argparse.Namespace) -> DrugProteinEmbeddingCNN:
    return DrugProteinEmbeddingCNN(
        drug_dim=args.drug_bits,
        protein_vocab_size=len(AA_ALPHABET) + 1,
        protein_embedding_dim=args.protein_embedding_dim,
        drug_hidden_dim=args.drug_hidden_dim,
        protein_channels=args.protein_channels,
        fusion_hidden_dim=args.fusion_hidden_dim,
        kernel_sizes=parse_hidden_kernels(args.kernel_sizes),
        dropout=args.dropout,
    )


def train_single_fold(
    fold_idx: int,
    fold_inputs: dict[str, Any],
    args: argparse.Namespace,
    device: str,
    fold_output_dir: Path,
) -> dict[str, Any]:
    (x_train, y_train), (x_val, y_val), (x_test, y_test), split_metadata = cross_validation_split(
        fold_inputs["folds_data"],
        test_fold=fold_idx,
        val_strategy=args.val_strategy,
        val_ratio=args.val_ratio,
        seed=args.seed + fold_idx,
    )

    train_frame = x_train.copy()
    train_frame["Label"] = y_train.to_numpy()
    val_frame = x_val.copy()
    val_frame["Label"] = y_val.to_numpy()
    test_frame = x_test.copy()
    test_frame["Label"] = y_test.to_numpy()

    ensure_required_columns(train_frame, split_name=f"fold_{fold_idx}_train")
    ensure_required_columns(val_frame, split_name=f"fold_{fold_idx}_val")
    ensure_required_columns(test_frame, split_name=f"fold_{fold_idx}_test")

    train_drug, train_protein = encode_drug_and_protein_features(
        smiles=train_frame["SMILES"].astype(str).tolist(),
        sequences=train_frame["Target Sequence"].astype(str).tolist(),
        drug_bits=args.drug_bits,
        protein_max_length=args.protein_max_length,
        drug_radius=args.drug_radius,
    )
    val_drug, val_protein = encode_drug_and_protein_features(
        smiles=val_frame["SMILES"].astype(str).tolist(),
        sequences=val_frame["Target Sequence"].astype(str).tolist(),
        drug_bits=args.drug_bits,
        protein_max_length=args.protein_max_length,
        drug_radius=args.drug_radius,
    )
    test_drug, test_protein = encode_drug_and_protein_features(
        smiles=test_frame["SMILES"].astype(str).tolist(),
        sequences=test_frame["Target Sequence"].astype(str).tolist(),
        drug_bits=args.drug_bits,
        protein_max_length=args.protein_max_length,
        drug_radius=args.drug_radius,
    )

    train_labels = y_train.to_numpy(dtype=np.float32)
    val_labels = y_val.to_numpy(dtype=np.float32)
    test_labels = y_test.to_numpy(dtype=np.float32)

    pin_memory = device.startswith("cuda")
    train_loader = build_loader(
        train_drug,
        train_protein,
        train_labels,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = build_loader(
        val_drug,
        val_protein,
        val_labels,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = build_loader(
        test_drug,
        test_protein,
        test_labels,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(args)
    trainer = DTITrainer(
        model=model,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    trainer.set_loaders(train_loader, val_loader, test_loader)
    pos_weight = trainer.handle_imbalanced_data(train_labels)

    checkpoint_path = fold_output_dir / "best_model.pt"
    history = trainer.train(
        num_epochs=args.epochs,
        pos_weight=pos_weight,
        early_stopping_patience=args.early_stopping_patience,
        monitor=args.monitor,
        checkpoint_path=checkpoint_path,
    )

    val_metrics = trainer.evaluate_loader(val_loader, threshold=args.decision_threshold)
    test_metrics = trainer.evaluate_loader(test_loader, threshold=args.decision_threshold)

    best_epoch = max(history, key=lambda item: item["monitor_value"])["epoch"]
    fold_result = {
        "fold": int(fold_idx),
        "split_metadata": split_metadata,
        "n_train": int(len(train_frame)),
        "n_val": int(len(val_frame)),
        "n_test": int(len(test_frame)),
        "best_epoch": int(best_epoch),
        "history": history,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }

    save_json(fold_result, fold_output_dir / "fold_result.json")
    save_json({"history": history}, fold_output_dir / "history.json")
    save_json(val_metrics, fold_output_dir / "val_metrics.json")
    save_json(test_metrics, fold_output_dir / "test_metrics.json")

    logger.info(
        "Fold %s finished | val_source=%s | best_epoch=%s | val_auroc=%s | test_auroc=%s",
        fold_idx,
        split_metadata["val_source"],
        best_epoch,
        "nan" if val_metrics["auroc"] is None else f"{val_metrics['auroc']:.4f}",
        "nan" if test_metrics["auroc"] is None else f"{test_metrics['auroc']:.4f}",
    )
    return fold_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a DrugBank DTI baseline with 5-fold cross-validation."
    )
    parser.add_argument(
        "--dataset",
        default="drugbank",
        help="Dataset directory under datasets/. Default: drugbank",
    )
    parser.add_argument("--num-folds", type=int, default=5, help="Number of DrugBank folds.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/drugbank_dti_cv"),
        help="Directory for fold checkpoints and summary JSON files.",
    )
    parser.add_argument(
        "--val-strategy",
        choices=["auto", "provided", "internal"],
        default="auto",
        help="How to choose validation data. Default auto falls back to internal split if val == test.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation ratio when an internal split is used.",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Max training epochs per fold.")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=12,
        help="Early stopping patience. Default keeps patience reasonably long for DrugBank.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Adam weight decay.")
    parser.add_argument("--drug-radius", type=int, default=2, help="Morgan fingerprint radius.")
    parser.add_argument("--drug-bits", type=int, default=2048, help="Morgan fingerprint size.")
    parser.add_argument(
        "--protein-max-length",
        type=int,
        default=1000,
        help="Protein token sequence length after truncation/padding.",
    )
    parser.add_argument(
        "--protein-embedding-dim",
        type=int,
        default=32,
        help="Protein token embedding dimension.",
    )
    parser.add_argument(
        "--protein-channels",
        type=int,
        default=128,
        help="Output channels for each protein CNN branch.",
    )
    parser.add_argument(
        "--drug-hidden-dim",
        type=int,
        default=256,
        help="Drug branch hidden dimension.",
    )
    parser.add_argument(
        "--fusion-hidden-dim",
        type=int,
        default=256,
        help="Fusion MLP hidden dimension.",
    )
    parser.add_argument(
        "--kernel-sizes",
        default="3,5,7",
        help="Comma-separated CNN kernel sizes for the protein branch.",
    )
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate.")
    parser.add_argument(
        "--monitor",
        choices=["auroc", "auprc", "f1", "neg_loss"],
        default="auroc",
        help="Validation metric used for checkpoint selection.",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=0.5,
        help="Threshold used for accuracy/precision/recall/F1 reporting.",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic CUDA kernels when available. This may reduce speed.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Explicit device string, for example cuda or cuda:0. Default auto-prefers CUDA.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.num_folds < 1:
        raise ValueError(f"num_folds must be >= 1, got {args.num_folds}")
    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {args.val_ratio}")
    if args.early_stopping_patience < 1:
        raise ValueError(
            f"early_stopping_patience must be >= 1, got {args.early_stopping_patience}"
        )
    if not (0.0 <= args.decision_threshold <= 1.0):
        raise ValueError(
            f"decision_threshold must be in [0, 1], got {args.decision_threshold}"
        )
    if args.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {args.batch_size}")
    if args.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {args.epochs}")
    parse_hidden_kernels(args.kernel_sizes)


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed, deterministic=args.deterministic)

    device = resolve_device(args.device, force_cpu=args.cpu)
    logger.info("Using device: %s", device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": args.dataset,
        "num_folds": args.num_folds,
        "output_dir": str(args.output_dir),
        "val_strategy": args.val_strategy,
        "val_ratio": args.val_ratio,
        "epochs": args.epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "drug_radius": args.drug_radius,
        "drug_bits": args.drug_bits,
        "protein_max_length": args.protein_max_length,
        "protein_embedding_dim": args.protein_embedding_dim,
        "protein_channels": args.protein_channels,
        "drug_hidden_dim": args.drug_hidden_dim,
        "fusion_hidden_dim": args.fusion_hidden_dim,
        "kernel_sizes": list(parse_hidden_kernels(args.kernel_sizes)),
        "dropout": args.dropout,
        "monitor": args.monitor,
        "decision_threshold": args.decision_threshold,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "device": device,
        "feature_description": {
            "drug": "Morgan fingerprint",
            "protein": "amino_acid_token_sequence",
        },
        "model_description": "DrugProteinEmbeddingCNN",
        "notes": [
            "Each DrugBank full_data_fold_i directory is treated as one independent split.",
            "Current DrugBank val.csv matches test.csv, so auto validation uses an internal split from train.csv.",
            "CUDA is preferred by default when available.",
        ],
    }
    save_json(config, args.output_dir / "config.json")

    folds_data = load_all_folds(dataset=args.dataset, num_folds=args.num_folds)
    fold_inputs = {"folds_data": folds_data}
    fold_results = []

    for fold_idx in range(args.num_folds):
        logger.info("=" * 80)
        logger.info("Starting fold %s / %s", fold_idx + 1, args.num_folds)
        logger.info("=" * 80)

        fold_output_dir = args.output_dir / f"fold_{fold_idx}"
        fold_output_dir.mkdir(parents=True, exist_ok=True)

        fold_result = train_single_fold(
            fold_idx=fold_idx,
            fold_inputs=fold_inputs,
            args=args,
            device=device,
            fold_output_dir=fold_output_dir,
        )
        fold_results.append(fold_result)

    summary = {
        "config": config,
        "fold_results": fold_results,
        "cross_validation_summary": summarize_fold_results(fold_results),
    }
    save_json(summary, args.output_dir / "cv_summary.json")

    test_summary = summary["cross_validation_summary"]["test_metrics"]
    logger.info(
        "CV complete | test_auroc_mean=%s | test_auprc_mean=%s | output_dir=%s",
        "nan" if test_summary["auroc"]["mean"] is None else f"{test_summary['auroc']['mean']:.4f}",
        "nan" if test_summary["auprc"]["mean"] is None else f"{test_summary['auprc']['mean']:.4f}",
        args.output_dir,
    )


if __name__ == "__main__":
    main()
