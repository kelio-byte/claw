"""
Train a baseline saved-model recommender for target-conditioned drug ranking.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from recommendation_common import (
    build_binary_metrics,
    build_feature_matrices,
    build_mlp_model,
    load_fold,
    save_json,
    set_seed,
)


def make_loader(
    drug_features: np.ndarray,
    protein_features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(drug_features).float(),
        torch.from_numpy(protein_features).float(),
        torch.from_numpy(labels.astype(np.float32)).unsqueeze(1),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    all_scores = []
    all_labels = []
    total_loss = 0.0
    loss_fn = nn.BCELoss()

    with torch.no_grad():
        for drug_batch, protein_batch, label_batch in loader:
            drug_batch = drug_batch.to(device)
            protein_batch = protein_batch.to(device)
            label_batch = label_batch.to(device)

            scores = model(drug_batch, protein_batch)
            loss = loss_fn(scores, label_batch)

            total_loss += loss.item() * label_batch.shape[0]
            all_scores.append(scores.cpu().numpy().reshape(-1))
            all_labels.append(label_batch.cpu().numpy().reshape(-1))

    y_score = np.concatenate(all_scores)
    y_true = np.concatenate(all_labels).astype(int)
    metrics = build_binary_metrics(y_true=y_true, y_score=y_score)
    metrics["loss"] = float(total_loss / max(len(loader.dataset), 1))
    return metrics


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    train_df = load_fold(fold=args.fold, split="train")
    val_df = load_fold(fold=args.fold, split="val")
    test_df = load_fold(fold=args.fold, split="test")

    train_drug, train_protein = build_feature_matrices(
        train_df,
        drug_bits=args.drug_bits,
        protein_max_length=args.protein_max_length,
    )
    val_drug, val_protein = build_feature_matrices(
        val_df,
        drug_bits=args.drug_bits,
        protein_max_length=args.protein_max_length,
    )
    test_drug, test_protein = build_feature_matrices(
        test_df,
        drug_bits=args.drug_bits,
        protein_max_length=args.protein_max_length,
    )

    train_labels = train_df["Label"].to_numpy()
    val_labels = val_df["Label"].to_numpy()
    test_labels = test_df["Label"].to_numpy()

    metadata = {
        "task_type": "binary_dti_ranking_proxy",
        "score_name": "predicted_interaction_probability",
        "fold": int(args.fold),
        "drug_bits": int(args.drug_bits),
        "protein_max_length": int(args.protein_max_length),
        "drug_dim": int(train_drug.shape[1]),
        "protein_dim": int(train_protein.shape[1]),
        "hidden_dims": [int(item) for item in args.hidden_dims.split(",") if item.strip()],
        "dropout": float(args.dropout),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "feature_description": {
            "drug": "Morgan fingerprint",
            "protein": "amino_acid_composition_plus_normalized_length",
        },
    }

    model = build_mlp_model(metadata).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.BCELoss()

    train_loader = make_loader(
        train_drug,
        train_protein,
        train_labels,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = make_loader(
        val_drug,
        val_protein,
        val_labels,
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_drug,
        test_protein,
        test_labels,
        batch_size=args.batch_size,
        shuffle=False,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "model.pt"

    best_val_auroc = float("-inf")
    best_epoch = -1
    history = []

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0.0

        for drug_batch, protein_batch, label_batch in train_loader:
            drug_batch = drug_batch.to(device)
            protein_batch = protein_batch.to(device)
            label_batch = label_batch.to(device)

            optimizer.zero_grad()
            scores = model(drug_batch, protein_batch)
            loss = loss_fn(scores, label_batch)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * label_batch.shape[0]

        train_loss = total_train_loss / max(len(train_loader.dataset), 1)
        val_metrics = evaluate(model, val_loader, device=device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_auroc": val_metrics["auroc"],
                "val_auprc": val_metrics["auprc"],
                "val_f1": val_metrics["f1"],
            }
        )

        if val_metrics["auroc"] > best_val_auroc:
            best_val_auroc = val_metrics["auroc"]
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    val_metrics = evaluate(model, val_loader, device=device)
    test_metrics = evaluate(model, test_loader, device=device)

    metadata.update(
        {
            "best_epoch": int(best_epoch),
            "best_val_auroc": float(best_val_auroc),
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "device": device,
        }
    )

    save_json(metadata, output_dir / "metadata.json")
    save_json({"history": history}, output_dir / "history.json")
    save_json(val_metrics, output_dir / "val_metrics.json")
    save_json(test_metrics, output_dir / "test_metrics.json")

    print(f"Saved model to: {best_model_path}")
    print(f"Best epoch: {best_epoch}")
    print(f"Validation AUROC: {val_metrics['auroc']:.4f}")
    print(f"Test AUROC: {test_metrics['auroc']:.4f}")
    print(f"Test AUPRC: {test_metrics['auprc']:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a baseline saved-model recommender on DrugBank fold data."
    )
    parser.add_argument("--fold", type=int, default=0, help="DrugBank fold number.")
    parser.add_argument("--output-dir", required=True, help="Directory for model artifacts.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--drug-bits", type=int, default=2048)
    parser.add_argument("--protein-max-length", type=int, default=1000)
    parser.add_argument("--hidden-dims", default="512,256,128")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
