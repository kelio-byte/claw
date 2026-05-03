---
name: dataloader-datasets
description: 'Load and process datasets from the datasets/ folder. Currently supports DrugBank with 5-fold cross-validation. Provides file paths, data structure, and loading code.'
argument-hint: 'Dataset name (e.g., drugbank) or task (e.g., load-drugbank-fold, validate-splits)'
---

# DataLoader Datasets

## DrugBank Dataset

**Location**: `datasets/drugbank/`

**Directory Structure**:
```
train_data0.csv    (fold 0 training set)
train_data1.csv    (fold 1 training set)
train_data2.csv    (fold 2 training set)
train_data3.csv    (fold 3 training set)
train_data4.csv    (fold 4 training set)
test_data_0.csv    (fold 0 test set)
test_data_1.csv    (fold 1 test set)
test_data_2.csv    (fold 2 test set)
test_data_3.csv    (fold 3 test set)
test_data_4.csv    (fold 4 test set)
```

**Data Schema** (all CSVs):

| Column | Type | Description |
|--------|------|-------------|
| SMILES | string (object) | Canonical SMILES notation of drug |
| Target Sequence | string (object) | Protein amino acid sequence |
| Label | numpy.int64 | Binary: 1 = binds, 0 = no binding |

**Statistics per fold**:
- Train: ~21,928 samples
- Test: ~5,484 samples

---

## How to Load Data

### Load a Single Fold

```python
import pandas as pd

fold = 0
train_df = pd.read_csv(f"datasets/drugbank/train_data{fold}.csv", index_col=0)
test_df = pd.read_csv(f"datasets/drugbank/test_data_{fold}.csv", index_col=0)

print(f"Train: {train_df.shape}, Test: {test_df.shape}")
print(train_df.head(2))
print(f"Columns: {list(train_df.columns)}")
print(f"Data types: {dict(train_df.dtypes)}")
```

**Return Type**:
- `pandas.DataFrame` with shape `(num_samples, 3)`
- Columns: `["SMILES", "Target Sequence", "Label"]`
- Data types: `{"SMILES": object, "Target Sequence": object, "Label": int64}`

**For GPU Training**:
Raw DataFrames are **not GPU-compatible**. Convert to tensors before training:
```python
import torch
import numpy as np

# Extract features and labels
X = train_df[["SMILES", "Target Sequence"]].values  # numpy array of strings
y = train_df["Label"].values                         # numpy int64 array

# For model training, you need to:
# 1. Encode SMILES (e.g., Morgan fingerprint, ECFP) -> numpy array -> torch tensor
# 2. Encode Target Sequence (e.g., one-hot, embedding indices) -> numpy array -> torch tensor
# 3. Convert labels -> torch.tensor(y, dtype=torch.long)

# Example: Convert label to GPU tensor
y_tensor = torch.tensor(y, dtype=torch.long)
if torch.cuda.is_available():
    y_tensor = y_tensor.cuda()

print(f"Label tensor device: {y_tensor.device}")  # CPU or CUDA
```

### Cross-Validation Loop (All 5 Folds)

```python
import pandas as pd

for fold in range(5):
    train_df = pd.read_csv(f"datasets/drugbank/train_data{fold}.csv", index_col=0)
    test_df = pd.read_csv(f"datasets/drugbank/test_data_{fold}.csv", index_col=0)
    
    # Extract features and labels
    X_train = train_df[["SMILES", "Target Sequence"]].to_numpy()
    y_train = train_df["Label"].to_numpy()
    
    X_test = test_df[["SMILES", "Target Sequence"]].to_numpy()
    y_test = test_df["Label"].to_numpy()
    
    print(f"Fold {fold}: Train={len(X_train)}, Test={len(X_test)}")
    
    # Train your model on this fold only
    # Do not concatenate train data from other folds
```

---

## Important Notes

**Fold Independence**: Each fold provides a **complete train/test split**. Do not concatenate `train_data*.csv` from multiple folds to create a larger training set. Samples may overlap across folds, introducing data leakage.

**Train/Test Separation**: Always keep `train_data{fold}.csv` and `test_data_{fold}.csv` separate. Test only after finalizing your model on the training set.

**Working Directory**: Run from the project root (`/root/projects/claw`) so that `datasets/` is accessible via relative paths.

---

## Reference Scripts

### Purpose of Each Script

| Script | Purpose | Use Case |
|--------|---------|----------|
| **load_single_fold.py** | Load train or test data from one fold | Direct single-fold inference, quick prototyping |
| **load_cv_folds.py** | Load all folds, perform integrity checks, enable cross-validation splits | Cross-validation experiments, fold statistics, data validation |

### load_single_fold.py

```bash
# Load training data from fold 0
python load_single_fold.py --fold 0 --split train

# Load test data from fold 0
python load_single_fold.py --fold 0 --split test
```

Returns a pandas DataFrame. For GPU training, convert to tensors (see "For GPU Training" section above).

### load_cv_folds.py

```bash
# Load all 5 folds, show statistics and integrity checks
python load_cv_folds.py --test_fold 0 --val_ratio 0.1

# Use in code:
from load_cv_folds import load_all_folds, cross_validation_split
folds_data = load_all_folds(dataset="drugbank", num_folds=5)
(X_train, y_train), (X_val, y_val), (X_test, y_test), metadata = cross_validation_split(
    folds_data, test_fold=0, val_ratio=0.1, seed=42
)
```

Returns tensors (numpy arrays) ready for model training. Handles validation set creation and fold statistics.

---

## References

- **Data Integrity**: [split_integrity_guardrails.md](./references/split_integrity_guardrails.md) — Validation checklist and verification code
- **Troubleshooting**: [troubleshooting.md](./references/troubleshooting.md) — Common issues and solutions