"""
Load all folds with cross-validation support.

Usage:
    python load_cv_folds.py --num_folds 5 --dataset drugbank --test_fold 0
"""

import argparse
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


def load_all_folds(dataset: str = "drugbank", num_folds: int = 5) -> Dict[int, Dict[str, pd.DataFrame]]:
    """
    Load all folds for a dataset.
    
    Args:
        dataset: Dataset name (drugbank)
        num_folds: Number of folds (default: 5)
    
    Returns:
        Dictionary: {fold_id: {"train": DataFrame, "test": DataFrame}}
    """
    folds_data = {}
    
    for fold in range(num_folds):
        base_path = Path("datasets") / dataset
        
        train_file = base_path / f"train_data{fold}.csv"
        test_file = base_path / f"test_data_{fold}.csv"
        
        splits = {}
        if train_file.exists():
            splits["train"] = pd.read_csv(train_file, index_col=0)
        if test_file.exists():
            splits["test"] = pd.read_csv(test_file, index_col=0)
        
        folds_data[fold] = splits
    
    return folds_data


def _row_multiset(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    normalized = df[columns].copy()
    for col in columns:
        normalized[col] = normalized[col].astype(str).fillna("<NA>")
    row_hash = pd.util.hash_pandas_object(normalized, index=False)
    return row_hash.value_counts().sort_index()


def splits_equivalent(df_a: pd.DataFrame, df_b: pd.DataFrame, columns: list[str]) -> bool:
    if len(df_a) != len(df_b):
        return False
    return _row_multiset(df_a, columns).equals(_row_multiset(df_b, columns))


def _overlap_size(df_a: pd.DataFrame, df_b: pd.DataFrame, columns: list[str]) -> int:
    a_keys = set(pd.util.hash_pandas_object(df_a[columns].astype(str), index=False).tolist())
    b_keys = set(pd.util.hash_pandas_object(df_b[columns].astype(str), index=False).tolist())
    return len(a_keys.intersection(b_keys))


def inspect_fold_integrity(folds_data: Dict[int, Dict[str, pd.DataFrame]]):
    key_cols = ["SMILES", "Target Sequence", "Label"]
    print("\n=== Fold Integrity Check ===\n")
    for fold_id, splits in folds_data.items():
        missing = [split for split in ["train", "test"] if split not in splits]
        if missing:
            print(f"Fold {fold_id}: missing splits -> {missing}")
            continue

        train_df = splits["train"]
        test_df = splits["test"]
        
        train_test_overlap = _overlap_size(train_df, test_df, key_cols)

        print(
            f"Fold {fold_id}: "
            f"train_size={len(train_df)}, "
            f"test_size={len(test_df)}, "
            f"overlap(train,test)={train_test_overlap}"
        )


def print_statistics(folds_data: Dict[int, Dict[str, pd.DataFrame]]):
    """Print statistics about loaded folds."""
    print("\n=== Dataset Statistics ===\n")
    
    for fold_id, splits in folds_data.items():
        print(f"Fold {fold_id}:")
        for split_name, df in splits.items():
            label_dist = df["Label"].value_counts().to_dict()
            print(f"  {split_name:8} | Samples: {len(df):6} | Labels: {label_dist}")
        print()


def cross_validation_split(
    folds_data: Dict[int, Dict[str, pd.DataFrame]],
    test_fold: int = 0,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """
    Prepare fold-local train/val/test data for a specified fold.

    Args:
        folds_data: Loaded folds data
        test_fold: Which fold to use as the held-out evaluation split
        val_ratio: Ratio of training data to use for validation (default: 0.1)
        seed: Random seed for internal validation split

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), metadata
        
    Note:
        Since there is no provided validation set, validation data is created
        by splitting the training data internally.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    # IMPORTANT:
    # Each DrugBank fold (train_data{fold}.csv, test_data_{fold}.csv) is a
    # complete train/test split. Do not concatenate train data from other folds.
    train_df = folds_data[test_fold]["train"]
    test_df = folds_data[test_fold]["test"]

    # Split training data into train and validation
    train_df, val_df = train_test_split(
        train_df,
        test_size=val_ratio,
        random_state=seed,
        shuffle=True,
        stratify=train_df["Label"].to_numpy(),
    )

    X_train = train_df[["SMILES", "Target Sequence"]]
    y_train = train_df["Label"]
    
    X_val = val_df[["SMILES", "Target Sequence"]]
    y_val = val_df["Label"]
    
    X_test = test_df[["SMILES", "Target Sequence"]]
    y_test = test_df["Label"]

    metadata = {
        "test_fold": test_fold,
        "train_source": f"train_data{test_fold}.csv",
        "val_source": f"internal_split_from_train (ratio={val_ratio})",
        "test_source": f"test_data_{test_fold}.csv",
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "test_size": int(len(test_df)),
    }
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load all cross-validation folds")
    parser.add_argument("--dataset", default="drugbank", help="Dataset name")
    parser.add_argument("--num_folds", type=int, default=5, help="Number of folds")
    parser.add_argument("--test_fold", type=int, default=0, help="Which fold to use for testing")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation ratio from training data")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for internal split")
    args = parser.parse_args()
    
    folds_data = load_all_folds(dataset=args.dataset, num_folds=args.num_folds)
    print_statistics(folds_data)
    inspect_fold_integrity(folds_data)

    print(f"\n=== Cross-Validation Split (Test Fold = {args.test_fold}) ===\n")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), metadata = cross_validation_split(
        folds_data,
        test_fold=args.test_fold,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print(f"Validation source: {metadata['val_source']}")
    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    print(f"Test set: {len(X_test)} samples")
