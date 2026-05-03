"""
Shared helpers for baseline drug recommendation workflows.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
SKILLS_DIR = SKILL_DIR.parent

DATASET_SCRIPT_DIR = SKILLS_DIR / "dataloader-datasets" / "scripts"
DTI_SCRIPT_DIR = SKILLS_DIR / "dti-prediction" / "scripts"

for path in [DATASET_SCRIPT_DIR, DTI_SCRIPT_DIR]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from drug_encoders import encode_drug_morgan  # noqa: E402
from load_single_fold import load_fold  # noqa: E402
from model_architectures import SimpleDTI_MLP  # noqa: E402


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_protein_composition(
    sequences: Iterable[str],
    max_length: int = 1000,
) -> np.ndarray:
    """
    Encode proteins as amino-acid composition plus normalized length.
    """
    sequences = list(sequences)
    features = np.zeros((len(sequences), len(AA_ALPHABET) + 1), dtype=np.float32)
    for row_idx, raw_sequence in enumerate(sequences):
        sequence = str(raw_sequence)[:max_length]
        effective_length = max(len(sequence), 1)
        for aa in sequence:
            aa_idx = AA_TO_INDEX.get(aa)
            if aa_idx is not None:
                features[row_idx, aa_idx] += 1.0
        features[row_idx, : len(AA_ALPHABET)] /= float(effective_length)
        features[row_idx, -1] = min(len(sequence), max_length) / float(max_length or 1)
    return features


def build_feature_matrices(
    frame: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: str = "Target Sequence",
    drug_bits: int = 2048,
    protein_max_length: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    if smiles_col not in frame.columns or target_col not in frame.columns:
        raise ValueError(
            f"Expected columns '{smiles_col}' and '{target_col}', got: {list(frame.columns)}"
        )

    drug_features = encode_drug_morgan(
        frame[smiles_col].astype(str).tolist(),
        n_bits=drug_bits,
    ).astype(np.float32)
    protein_features = encode_protein_composition(
        frame[target_col].astype(str).tolist(),
        max_length=protein_max_length,
    ).astype(np.float32)
    return drug_features, protein_features


def build_binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= 0.5).astype(int)

    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_json(data: Dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_mlp_model(metadata: Dict) -> SimpleDTI_MLP:
    return SimpleDTI_MLP(
        drug_dim=int(metadata["drug_dim"]),
        protein_dim=int(metadata["protein_dim"]),
        hidden_dims=list(metadata["hidden_dims"]),
        dropout=float(metadata["dropout"]),
    )


def load_model_bundle(
    model_dir: Path,
    device: str,
) -> Tuple[torch.nn.Module, Dict]:
    metadata = load_json(model_dir / "metadata.json")
    model = build_mlp_model(metadata)
    state_dict = torch.load(model_dir / "model.pt", map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, metadata


def load_drugbank_candidate_panel(fold: int) -> pd.DataFrame:
    frames = [
        load_fold(fold=fold, split=split)[["SMILES"]]
        for split in ["train", "val", "test"]
    ]
    merged = pd.concat(frames, ignore_index=True)
    unique_smiles = merged.drop_duplicates(subset=["SMILES"]).reset_index(drop=True)
    return unique_smiles
