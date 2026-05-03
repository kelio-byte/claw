"""
Split-aware training utilities for DTI prediction.

Design goals:
- DataFrames are used only before this layer.
- Training consumes encoded arrays / tensors through DataLoader.
- Train / val / test are passed explicitly instead of being randomly re-split.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _as_tensor(array: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(array, torch.Tensor):
        return array.detach().clone()
    return torch.from_numpy(np.asarray(array))


def build_array_loader(
    drug_features: np.ndarray | torch.Tensor,
    protein_features: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> DataLoader:
    """
    Build a TensorDataset/DataLoader from already-encoded arrays.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    drug_tensor = _as_tensor(drug_features).float()
    protein_tensor = _as_tensor(protein_features).float()
    label_tensor = _as_tensor(labels).float().reshape(-1, 1)

    if drug_tensor.shape[0] != protein_tensor.shape[0] or drug_tensor.shape[0] != label_tensor.shape[0]:
        raise ValueError(
            "Mismatched sample counts: "
            f"drug={drug_tensor.shape[0]}, protein={protein_tensor.shape[0]}, labels={label_tensor.shape[0]}"
        )

    dataset = TensorDataset(drug_tensor, protein_tensor, label_tensor)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    single_class = np.unique(y_true).size < 2

    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "single_class": bool(single_class),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if single_class:
        metrics["auroc"] = None
        metrics["auprc"] = None
    else:
        metrics["auroc"] = float(roc_auc_score(y_true, y_score))
        metrics["auprc"] = float(average_precision_score(y_true, y_score))
    return metrics


class DTITrainer:
    """Trainer that operates on explicit train/val/test DataLoader objects."""

    def __init__(
        self,
        model: nn.Module,
        device: str | None = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=4,
        )
        self.history: list[dict[str, Any]] = []
        self.train_loader: DataLoader | None = None
        self.val_loader: DataLoader | None = None
        self.test_loader: DataLoader | None = None

    def set_loaders(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader | None = None,
    ) -> None:
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

    def prepare_data(
        self,
        train_drug_features: np.ndarray | torch.Tensor,
        train_protein_features: np.ndarray | torch.Tensor,
        train_labels: np.ndarray | torch.Tensor,
        val_drug_features: np.ndarray | torch.Tensor,
        val_protein_features: np.ndarray | torch.Tensor,
        val_labels: np.ndarray | torch.Tensor,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool | None = None,
    ) -> None:
        """
        Build explicit train/val loaders from pre-split arrays.
        """
        train_loader = build_array_loader(
            train_drug_features,
            train_protein_features,
            train_labels,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = build_array_loader(
            val_drug_features,
            val_protein_features,
            val_labels,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        self.set_loaders(train_loader, val_loader)

    def handle_imbalanced_data(self, labels: np.ndarray | torch.Tensor) -> float:
        labels_np = np.asarray(labels).astype(int)
        n_pos = int(np.sum(labels_np == 1))
        n_neg = int(np.sum(labels_np == 0))
        if n_pos == 0:
            raise ValueError("Cannot compute pos_weight: no positive samples in labels.")
        pos_weight = float(n_neg / n_pos)
        logger.info("Class imbalance - Pos: %s, Neg: %s, Weight: %.4f", n_pos, n_neg, pos_weight)
        return pos_weight

    def train_epoch(self, loss_fn: nn.Module, pos_weight: torch.Tensor | None = None) -> float:
        if self.train_loader is None:
            raise RuntimeError("Train loader is not set.")

        self.model.train()
        total_loss = 0.0
        total_examples = 0

        for drug_batch, protein_batch, label_batch in self.train_loader:
            drug_batch = drug_batch.to(self.device)
            protein_batch = protein_batch.to(self.device)
            label_batch = label_batch.to(self.device)

            predictions = self.model(drug_batch, protein_batch)
            losses = loss_fn(predictions, label_batch)
            if pos_weight is not None:
                sample_weights = torch.where(label_batch > 0.5, pos_weight, 1.0)
                loss = (losses * sample_weights).mean()
            else:
                loss = losses.mean()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            batch_size = label_batch.shape[0]
            total_loss += loss.item() * batch_size
            total_examples += batch_size

        return total_loss / max(total_examples, 1)

    def evaluate_loader(self, loader: DataLoader, threshold: float = 0.5) -> dict[str, Any]:
        self.model.eval()
        total_loss = 0.0
        total_examples = 0
        all_scores: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        loss_fn = nn.BCELoss(reduction="none")

        with torch.no_grad():
            for drug_batch, protein_batch, label_batch in loader:
                drug_batch = drug_batch.to(self.device)
                protein_batch = protein_batch.to(self.device)
                label_batch = label_batch.to(self.device)

                predictions = self.model(drug_batch, protein_batch)
                losses = loss_fn(predictions, label_batch)

                batch_size = label_batch.shape[0]
                total_loss += losses.mean().item() * batch_size
                total_examples += batch_size
                all_scores.append(predictions.cpu().numpy().reshape(-1))
                all_labels.append(label_batch.cpu().numpy().reshape(-1))

        y_score = np.concatenate(all_scores)
        y_true = np.concatenate(all_labels).astype(int)
        metrics = _binary_metrics(y_true, y_score, threshold=threshold)
        metrics["loss"] = float(total_loss / max(total_examples, 1))
        return metrics

    def train(
        self,
        num_epochs: int = 60,
        pos_weight: float | None = None,
        early_stopping_patience: int = 10,
        monitor: str = "auroc",
        checkpoint_path: str | Path = "best_model.pt",
    ) -> list[dict[str, Any]]:
        if self.train_loader is None or self.val_loader is None:
            raise RuntimeError("Call set_loaders() or prepare_data() before train().")
        if early_stopping_patience < 1:
            raise ValueError(f"early_stopping_patience must be >= 1, got {early_stopping_patience}")

        loss_fn = nn.BCELoss(reduction="none")
        pos_weight_tensor = None if pos_weight is None else torch.tensor(float(pos_weight), device=self.device)

        best_state_dict = None
        best_monitor = float("-inf")
        best_epoch = 1
        patience_counter = 0
        checkpoint_path = Path(checkpoint_path)

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(loss_fn, pos_weight=pos_weight_tensor)
            val_metrics = self.evaluate_loader(self.val_loader, threshold=0.5)

            if monitor == "auroc":
                monitored = val_metrics["auroc"]
            elif monitor == "auprc":
                monitored = val_metrics["auprc"]
            elif monitor == "f1":
                monitored = val_metrics["f1"]
            elif monitor == "neg_loss":
                monitored = -val_metrics["loss"]
            else:
                raise ValueError(f"Unsupported monitor: {monitor}")

            monitor_name = monitor
            if monitored is None:
                monitored = -val_metrics["loss"]
                monitor_name = "neg_loss_fallback"

            history_row = {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_metrics["loss"]),
                "val_auroc": val_metrics["auroc"],
                "val_auprc": val_metrics["auprc"],
                "val_f1": float(val_metrics["f1"]),
                "monitor_name": monitor_name,
                "monitor_value": float(monitored),
            }
            self.history.append(history_row)

            logger.info(
                "Epoch %s/%s - Train Loss: %.4f, Val Loss: %.4f, Val AUROC: %s, Val F1: %.4f",
                epoch,
                num_epochs,
                train_loss,
                val_metrics["loss"],
                "nan" if val_metrics["auroc"] is None else f"{val_metrics['auroc']:.4f}",
                val_metrics["f1"],
            )

            self.scheduler.step(monitored)

            if best_state_dict is None or monitored > best_monitor:
                best_state_dict = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                best_monitor = float(monitored)
                best_epoch = int(epoch)
                patience_counter = 0
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state_dict, checkpoint_path)
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                logger.info("Early stopping at epoch %s", epoch)
                break

        if best_state_dict is None:
            raise RuntimeError("No checkpoint was saved during training.")

        self.model.load_state_dict(best_state_dict)
        logger.info("Best epoch: %s | Best monitored metric: %.4f", best_epoch, best_monitor)
        return self.history


def evaluate_on_test_set(
    model: nn.Module,
    test_drug_features: np.ndarray | torch.Tensor,
    test_protein_features: np.ndarray | torch.Tensor,
    test_labels: np.ndarray | torch.Tensor,
    device: str | None = None,
    batch_size: int = 64,
    threshold: float = 0.5,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> dict[str, Any]:
    """
    Evaluate a trained model on a test split.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    test_loader = build_array_loader(
        test_drug_features,
        test_protein_features,
        test_labels,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    trainer = DTITrainer(model=model, device=device)
    trainer.set_loaders(test_loader, test_loader)
    return trainer.evaluate_loader(test_loader, threshold=threshold)


def cross_validation_training(
    fold_splits: Iterable[dict[str, tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]]],
    model_factory: Callable[[], nn.Module],
    num_epochs: int = 60,
    early_stopping_patience: int = 10,
    batch_size: int = 64,
    device: str | None = None,
    monitor: str = "auroc",
) -> list[dict[str, Any]]:
    """
    Train across explicit fold splits.

    Expected fold_splits format:
    [
        {
            "train": (train_drug, train_protein, train_labels),
            "val": (val_drug, val_protein, val_labels),
            "test": (test_drug, test_protein, test_labels),
        },
        ...
    ]
    """
    results: list[dict[str, Any]] = []

    for fold_idx, fold_data in enumerate(fold_splits):
        logger.info("\n%s", "=" * 50)
        logger.info("Fold %s", fold_idx + 1)
        logger.info("%s", "=" * 50)

        train_drug, train_protein, train_labels = fold_data["train"]
        val_drug, val_protein, val_labels = fold_data["val"]
        test_drug, test_protein, test_labels = fold_data["test"]

        trainer = DTITrainer(model_factory(), device=device)
        trainer.prepare_data(
            train_drug,
            train_protein,
            train_labels,
            val_drug,
            val_protein,
            val_labels,
            batch_size=batch_size,
        )
        pos_weight = trainer.handle_imbalanced_data(train_labels)
        trainer.train(
            num_epochs=num_epochs,
            pos_weight=pos_weight,
            early_stopping_patience=early_stopping_patience,
            monitor=monitor,
            checkpoint_path=Path(f"best_model_fold_{fold_idx}.pt"),
        )

        val_metrics = trainer.evaluate_loader(trainer.val_loader, threshold=0.5)
        test_metrics = evaluate_on_test_set(
            trainer.model,
            test_drug,
            test_protein,
            test_labels,
            device=trainer.device,
            batch_size=batch_size,
        )
        results.append(
            {
                "fold": int(fold_idx),
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
            }
        )
        logger.info("Fold %s Test AUROC: %s", fold_idx + 1, test_metrics["auroc"])

    return results
