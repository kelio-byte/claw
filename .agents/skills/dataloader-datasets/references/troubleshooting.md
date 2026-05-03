# Troubleshooting Guide

## Common Issues and Solutions

### 1. FileNotFoundError: Dataset Files Not Found

**Problem**: `FileNotFoundError: [Errno 2] No such file or directory: 'datasets/drugbank/...'`

**Causes**:
- Working directory is not the project root
- Dataset files not prepared or moved to wrong location
- Typo in dataset/fold name

**Solutions**:
```python
# Check current working directory
import os
print(os.getcwd())

# Should output: /root/projects/claw

# Verify files exist
from pathlib import Path
for fold in range(5):
    train_path = Path(f"datasets/drugbank/train_data{fold}.csv")
    test_path = Path(f"datasets/drugbank/test_data_{fold}.csv")
    print(f"Fold {fold}: train={train_path.exists()}, test={test_path.exists()}")
```

---

### 2. Empty or Corrupted CSV Files

**Problem**: `pd.read_csv()` returns empty DataFrame or raises parsing error

**Diagnosis**:
```python
import pandas as pd

# Check file size
from pathlib import Path
csv_file = Path("datasets/drugbank/train_data0.csv")
print(f"File size: {csv_file.stat().st_size} bytes")

# Try reading with error handling
df = pd.read_csv(csv_file, index_col=0, on_bad_lines='skip')
print(f"Shape: {df.shape}")
print(df.head())
```

**Solutions**:
- Re-download or regenerate the dataset
- Check CSV encoding (should be UTF-8)
- Verify data schema matches expected columns: [SMILES, Target Sequence, Label]

---

### 3. Missing Columns

**Problem**: `KeyError: 'SMILES'` or other column not found

**Causes**:
- CSV file has different schema
- Extra/missing columns in data

**Solution**:
```python
import pandas as pd

df = pd.read_csv("datasets/drugbank/train_data0.csv", index_col=0)
print(f"Columns: {df.columns.tolist()}")
print(df.head())

# Should show: ['SMILES', 'Target Sequence', 'Label']
```

**If columns are different**: Update encoding or modify CSV files to match expected schema.

---

### 4. Data Type Issues

**Problem**: Label is string instead of numeric, or SMILES contains NaN

**Diagnosis**:
```python
import pandas as pd

df = pd.read_csv("datasets/drugbank/train_data0.csv", index_col=0)

print(f"Data types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isna().sum()}")
print(f"\nLabel unique values: {df['Label'].unique()}")
```

**Solutions**:
```python
# Convert Label to integer if needed
df['Label'] = df['Label'].astype(int)

# Handle missing SMILES
df = df.dropna(subset=['SMILES', 'Target Sequence'])

# Save corrected data
df.to_csv("datasets/drugbank/train_data0.csv")
```

---

### 5. Class Imbalance Warning

**Problem**: Model training fails due to extreme class imbalance

**Diagnosis**:
```python
import pandas as pd

df = pd.read_csv("datasets/drugbank/train_data0.csv", index_col=0)
print(df['Label'].value_counts())
```

**Solutions**:
- Use class weights in loss function
- Apply oversampling/undersampling
- Use stratified sampling for train/val split

```python
from sklearn.utils.class_weight import compute_class_weight

y = df['Label']
class_weights = compute_class_weight('balanced', classes=[0, 1], y=y)
print(f"Class weights: {class_weights}")
```

---

### 6. Memory Issues Loading Large Datasets

**Problem**: `MemoryError` or slow loading when loading all folds

**Solutions**:
```python
# Load data in chunks
import pandas as pd

dfs = []
for fold in range(5):
    train_file = f"datasets/drugbank/train_data{fold}.csv"
    df = pd.read_csv(train_file, index_col=0, nrows=1000)  # Load subset
    dfs.append(df)

combined = pd.concat(dfs)

# Or use lazy loading with generators
def load_fold_generator(dataset="drugbank"):
    for fold in range(5):
        df = pd.read_csv(f"datasets/{dataset}/train_data{fold}.csv", index_col=0)
        yield df
```

---

### 7. Pickle File Issues

**Problem**: `pickle.UnpicklingError` when loading pickle files

**Causes**:
- File corrupted
- Python version mismatch
- Incorrect file format

**Solution**:
```python
import pickle

pkl_file = "datasets/drugbank/full_data_all_folds/train_arr.pkl"

try:
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded successfully. Type: {type(data)}")
except Exception as e:
    print(f"Error: {e}")
    print("Try regenerating pickle files from CSV data")
```

---

### 8. Cross-Validation Split Issues

**Problem**: Train/Val/Test sets overlap or have unexpected sizes

**Diagnosis**:
```python
from scripts.unified_dataloader import DataLoader

for fold in range(5):
    loader = DataLoader(dataset="drugbank", fold=fold)
    train = loader.get_split("train")
    val = loader.get_split("val")
    test = loader.get_split("test")
    
    print(f"Fold {fold}: train={len(train)}, val={len(val)}, test={len(test)}")
    
    # Check for overlap
    train_idx = set(train.index)
    val_idx = set(val.index)
    test_idx = set(test.index)
    
    overlap = train_idx & val_idx & test_idx
    if overlap:
        print(f"  WARNING: Found {len(overlap)} overlapping indices!")
```

---

---

## Validation Commands

```bash
# Load and inspect DrugBank fold 0
python .agents/skills/dataloader-datasets/scripts/load_single_fold.py --fold 0 --split train

# Test cross-validation with statistics and integrity checks
python .agents/skills/dataloader-datasets/scripts/load_cv_folds.py --dataset drugbank --test_fold 0

# Or verify manually using the verification checklist from split_integrity_guardrails.md
```

---

## Adding New Datasets: Checklist

When adding Davis or KIBA:

- [ ] Create flat directory structure: `datasets/{name}/`
- [ ] Prepare CSV files with naming: `train_data0.csv`, `train_data1.csv`, ..., `test_data_0.csv`, `test_data_1.csv`, etc.
- [ ] Schema must match: `SMILES`, `Target Sequence`, `Label` columns
- [ ] Verify no train/test overlap using verification checklist from split_integrity_guardrails.md
- [ ] Update `load_single_fold.py` and `load_cv_folds.py` if needed for dataset-specific logic
- [ ] Test loading: `python scripts/load_single_fold.py --fold 0 --split train` and `python scripts/load_cv_folds.py --test_fold 0`
- [ ] Commit changes to repository

---

## Contacting Support

If issues persist:
1. Check working directory: `import os; print(os.getcwd())`
2. Verify files: `ls -la datasets/drugbank/`
3. Run verification checklist from split_integrity_guardrails.md
4. Share error message and file structure output
