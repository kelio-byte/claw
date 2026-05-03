"""
Load a single fold from DrugBank dataset.

Usage:
    python load_single_fold.py --fold 0 --split train
"""

import argparse
import pandas as pd
from pathlib import Path


def load_fold(fold: int = 0, split: str = "train"):
    """
    Load a specific split from a DrugBank fold.
    
    Args:
        fold: Fold number (0-4)
        split: One of ["train", "test"]
    
    Returns:
        DataFrame with columns: SMILES, Target Sequence, Label
    """
    base_path = Path("datasets/drugbank")
    
    if split == "train":
        csv_file = base_path / f"train_data{fold}.csv"
    elif split == "test":
        csv_file = base_path / f"test_data_{fold}.csv"
    else:
        raise ValueError(f"split must be 'train' or 'test', got {split}")
    
    if not csv_file.exists():
        raise FileNotFoundError(f"File not found: {csv_file}")
    
    df = pd.read_csv(csv_file, index_col=0)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load DrugBank fold data")
    parser.add_argument("--fold", type=int, default=0, help="Fold number (0-4)")
    parser.add_argument("--split", default="train", choices=["train", "test"])
    args = parser.parse_args()
    
    df = load_fold(fold=args.fold, split=args.split)
    print(f"Loaded {args.split} split from fold {args.fold}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nLabel distribution:\n{df['Label'].value_counts()}")
