# Split Integrity Guardrails

Use this checklist before any DTI training run.

## Mandatory checks

1. Schema is valid for every split:
- required columns: `SMILES`, `Target Sequence`, `Label`

2. No data leakage between train and test:
- ensure train/test are cleanly separated

3. Label health:
- each split should contain both classes (0 and 1) for stable metrics

4. File integrity:
- all fold files (train_data*.csv, test_data_*.csv) exist and are readable

## Verification Checklist

```python
import pandas as pd
from pathlib import Path

# Check all folds exist and have correct schema
for fold in range(5):
    train_file = Path(f"datasets/drugbank/train_data{fold}.csv")
    test_file = Path(f"datasets/drugbank/test_data_{fold}.csv")
    
    assert train_file.exists(), f"Missing {train_file}"
    assert test_file.exists(), f"Missing {test_file}"
    
    train_df = pd.read_csv(train_file, index_col=0)
    test_df = pd.read_csv(test_file, index_col=0)
    
    # Verify schema
    assert list(train_df.columns) == ["SMILES", "Target Sequence", "Label"]
    assert list(test_df.columns) == ["SMILES", "Target Sequence", "Label"]
    
    # Verify no overlap
    train_set = set(train_df.index)
    test_set = set(test_df.index)
    assert len(train_set & test_set) == 0, f"Fold {fold}: data leakage detected!"
    
    # Verify labels
    assert set(train_df["Label"].unique()) == {0, 1}
    assert set(test_df["Label"].unique()) == {0, 1}
    
    print(f"✓ Fold {fold}: OK")
```

## Notes on Validation Strategy

Since DrugBank folds provide **only train/test splits** (no separate validation set):

1. **For hyperparameter tuning**: Create validation set by splitting training data internally
   ```python
   from sklearn.model_selection import train_test_split
   train_val, val = train_test_split(train_df, test_size=0.1, random_state=42, 
                                     stratify=train_df["Label"])
   ```

2. **For final evaluation**: Always use the held-out test set only after model is finalized
