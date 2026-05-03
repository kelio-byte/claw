# Critical Considerations & Best Practices

This document covers important considerations throughout the DTI prediction pipeline.

## Data Loading & Preprocessing

### 0. DataFrame Is An Ingress Layer, Not A Training Representation
```python
# Good pattern:
# DataFrame -> python lists / numpy arrays -> tensors -> DataLoader

train_df = load_fold(fold=0, split="train")

smiles = train_df["SMILES"].astype(str).tolist()
sequences = train_df["Target Sequence"].astype(str).tolist()
labels = train_df["Label"].to_numpy(dtype=np.float32)

drug_features = encode_drug_morgan(smiles).astype(np.float32)
protein_features = encode_protein_onehot(sequences, max_length=1000).astype(np.float32)

train_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(drug_features),
        torch.from_numpy(protein_features),
        torch.from_numpy(labels).unsqueeze(1),
    ),
    batch_size=64,
    shuffle=True,
)
```

**Rule**:
- use DataFrames for loading, split validation, filtering, and reporting
- do not run row-wise DataFrame work inside the epoch loop
- do not re-encode SMILES / sequences every epoch
- cache encoded arrays if repeated experiments are expected

### 1. Handling Invalid SMILES
```python
# Always validate before encoding
from rdkit import Chem

valid_smiles = []
for smiles in raw_smiles:
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        valid_smiles.append(smiles)
    else:
        print(f"Invalid SMILES: {smiles}")
```

**Impact**: ~5-10% of SMILES may be invalid
**Solution**: Filter out or pad with zero vectors

### 2. Handling Truncated Sequences
```python
# Check sequence quality
sequences = data['Target Sequence']
invalid_seqs = [s for s in sequences if len(s) < 50]  # Too short?

# Options:
# 1. Remove: Remove samples with short sequences
# 2. Pad: Add padding (but this adds signal)
# 3. Skip: Ignore in downstream analysis
```

**Impact**: Can hurt model generalization
**Solution**: Document and handle explicitly

### 3. Ensuring Train/Val/Test Split
```python
# If the dataset already provides split files, respect them.
# For current DrugBank fold files:
# - use train.csv of the current fold as the train pool
# - use test.csv of the current fold as the held-out test split
# - if val.csv duplicates test.csv, create an internal val split from train.csv
```

**Impact**: Data leakage ruins evaluation
**Solution**: Always verify no overlap

---

## Normalization & Feature Scaling

### 1. Importance
```python
# Without scaling: Features with large ranges dominate
# Example: MW (0-1000) vs LogP (0-10)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
features_train_scaled = scaler.fit_transform(X_train)
features_val_scaled = scaler.transform(X_val)  # Use train stats!

# Don't fit scaler on val/test - use training statistics
```

**Impact**: ~10-20% performance improvement
**Solution**: Always normalize

### 2. Scaling Per Component
```python
# When combining encodings, scale each separately
from sklearn.preprocessing import StandardScaler

morgan = encode_drug_morgan(smiles)
descriptors = encode_drug_descriptors(smiles)

# Normalize each independently
scaler_morgan = StandardScaler()
morgan_scaled = scaler_morgan.fit_transform(morgan)

scaler_desc = StandardScaler()
descriptors_scaled = scaler_desc.fit_transform(descriptors)

# Then concatenate
features = np.concatenate([morgan_scaled, descriptors_scaled], axis=1)
```

**Impact**: Prevents one component from dominating
**Solution**: Scale before concatenation

---

## Loss Functions & Class Imbalance

### 1. Detecting Imbalance
```python
import numpy as np

n_pos = np.sum(labels == 1)
n_neg = np.sum(labels == 0)
ratio = n_pos / n_neg

print(f"Positive: {n_pos}, Negative: {n_neg}")
print(f"Ratio: {ratio:.3f}")
print(f"Imbalanced: {ratio < 0.3 or ratio > 3}")
```

### 2. Handling Imbalance
```python
import torch
import torch.nn as nn

# Option 1: If the model outputs logits
pos_weight = n_neg / n_pos
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

# Option 1b: If the model already applies sigmoid and outputs probabilities
loss_fn = nn.BCELoss()
weights = torch.where(labels == 1, pos_weight, 1.0)
weighted_loss = loss_fn(preds, labels) * weights

# Option 2: Focal Loss (downweight easy samples)
from focal_loss import FocalLoss
loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
```

**When to use**:
- `BCEWithLogitsLoss`: preferred when the model outputs logits
- weighted `BCELoss`: use only if the model already outputs probabilities
- Focal Loss: Soft label weighting
- Class weights: Fine-grained control when loss / output contracts are consistent

---

## Optimization & Learning Rate

### 1. Learning Rate Selection
```python
# Rule of thumb:
# - Too high (1e-1): Loss explodes, NaN
# - Too low (1e-6): Training too slow
# - Just right (1e-3): Steady decrease

import torch.optim as optim

lr = 1e-3  # Default starting point
optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
```

### 2. Learning Rate Scheduling
```python
# Reduce LR when validation metric plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',        # Maximize AUC
    factor=0.5,        # Multiply by 0.5
    patience=10,       # Wait 10 epochs
)

# In training loop
for epoch in range(num_epochs):
    val_auc = evaluate()
    scheduler.step(val_auc)
```

### 3. Weight Decay (L2 Regularization)
```python
# Adds penalty for large weights
optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-5  # Typical value
)

# Prevents overfitting by keeping weights small
```

---

## Batch Processing & Data Loading

### 1. Batch Size Effects
```python
# Small batch (8): More stable updates, less memory
# Large batch (128): Faster GPU utilization, may generalize worse
# Sequence models on DrugBank often start well at 32-64
# MLPs can usually handle 128-512

from torch.utils.data import DataLoader

batch_sizes = [16, 32, 64, 128]
# Try different sizes, pick best validation performance
```

### 2. Shuffle & Sampling
```python
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,      # Randomize order
    num_workers=4,     # Parallel data loading
    pin_memory=True    # GPU transfer optimization
)
```

### 3. Handling Variable-Length Sequences
```python
# For sequences of different lengths:

def collate_sequences(batch):
    """Custom collate function"""
    max_len = max(len(s) for s, _ in batch)
    
    sequences = []
    for s, label in batch:
        # Pad to max length
        padded = np.pad(s, (0, max_len - len(s)))
        sequences.append(padded)
    
    return torch.FloatTensor(sequences), torch.FloatTensor([l for _, l in batch])

loader = DataLoader(
    dataset,
    batch_size=32,
    collate_fn=collate_sequences
)
```

---

## Evaluation & Metrics

### 1. Appropriate Metrics
```python
from sklearn.metrics import (
    roc_auc_score,          # Threshold-independent
    f1_score,               # Balance precision/recall
    precision_recall_curve, # For class imbalance
    confusion_matrix,       # For detailed analysis
)

# Use AUC for ranking, F1 for classification
auc = roc_auc_score(y_true, y_pred_proba)
f1 = f1_score(y_true, (y_pred_proba > 0.5).astype(int))
```

### 2. Cross-Validation
```python
# Preferred for current DrugBank layout:
# for fold in range(5):
#     train_df = load_fold(fold, "train")
#     val_df = load_fold(fold, "val")
#     test_df = load_fold(fold, "test")
#     ...
#
# Do not rebuild CV by concatenating train splits from other folds.
# If val == test for the shipped data:
#     split an internal validation subset from that fold's train.csv
```

### 3. Significance Testing
```python
# Are differences significant?
from scipy import stats

auc1 = [0.75, 0.76, 0.74, 0.77, 0.76]
auc2 = [0.78, 0.79, 0.77, 0.80, 0.78]

# T-test
t_stat, p_value = stats.ttest_ind(auc1, auc2)
print(f"p-value: {p_value:.4f}")
if p_value < 0.05:
    print("Statistically significant difference")
```

---

## Overfitting Prevention

### 1. Early Stopping
```python
best_auc = 0
patience = 10
patience_counter = 0

for epoch in range(num_epochs):
    train()
    val_auc = evaluate()
    
    if val_auc > best_auc:
        best_auc = val_auc
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pt')
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print(f"Early stopping at epoch {epoch}")
        break
```

### 4. Epoch Count Should Match Experiment Intent
```python
# Smoke test:
epochs = 3 to 10

# Real DrugBank baseline:
epochs = 30 to 80
early_stop = 8 to 15

# Stronger pretrained / GPU models:
epochs = 20 to 60
early_stop = 5 to 10
```

**Rule**:
- small epoch counts are for smoke tests only
- a reported DrugBank baseline should usually allow enough room to converge with early stopping
- do not pick `5-15` epochs as the default benchmark setting unless runtime constraints are explicit

### 2. Dropout
```python
# Randomly zero activations during training
# Forces network to learn redundant representations

model = nn.Sequential(
    nn.Linear(256, 128),
    nn.Dropout(0.3),  # 30% chance of zeroing
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 1)
)
```

### 3. L1 & L2 Regularization
```python
# L2 (weight decay): Keep weights small
optimizer = optim.Adam(model.parameters(), weight_decay=1e-5)

# L1: Sparse weights (fewer connections)
def l1_loss(model, lambda_l1=1e-5):
    l1 = torch.tensor(0., requires_grad=True)
    for param in model.parameters():
        l1 = l1 + torch.sum(torch.abs(param))
    return lambda_l1 * l1

# In training loop:
loss = ce_loss + l1_loss(model)
```

---

## GPU Optimization

### 1. Memory Management
```python
# Check GPU memory
torch.cuda.empty_cache()
print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# Reduce batch size if OOM
batch_size = 64 if torch.cuda.get_device_properties(0).total_memory > 10e9 else 32
```

### 2. Mixed Precision Training
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for epoch in range(num_epochs):
    for batch in train_loader:
        with autocast():  # Use half precision
            loss = model(batch)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

**Impact**: 2-3x speedup, minimal accuracy loss

### 3. Distributed Training
```python
# For multi-GPU training
import torch.nn as nn

model = nn.DataParallel(model)  # Simple
# or use torch.distributed.launch for better control
```

---

## Common Failure Modes

| Issue | Cause | Solution |
|-------|-------|----------|
| NaN loss | Invalid SMILES, padding, bad LR | Filter SMILES, check shapes, lower LR |
| Won't converge | LR too small | Increase learning rate |
| Exploding loss | LR too high, unscaled features | Lower LR, normalize features |
| Poor generalization | Overfitting | Add dropout, early stopping, L2 reg |
| Shape mismatch | Feature dimension wrong | Check encoding output shape |
| Out of memory | Batch too large | Reduce batch size, use grad accumulation |
| Very slow training | Bad GPU usage | Check GPU utilization (torch-utils) |

---

## Reproducibility

### 1. Set Random Seeds
```python
import random
import numpy as np
import torch

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Ensure deterministic behavior (slower)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

### 2. Log Everything
```python
import json

config = {
    'model': 'SimpleDTI_MLP',
    'drug_encoding': 'morgan_2048',
    'protein_encoding': 'onehot_1000',
    'batch_size': 32,
    'learning_rate': 1e-3,
    'epochs': 50,
}

with open('config.json', 'w') as f:
    json.dump(config, f)
```

### 3. Version Control
```bash
# Track dependencies
pip freeze > requirements.txt

# Log model checkpoints
# Include hyperparameters in checkpoint name
```

---

## Debugging Checklist

- [ ] Data: Validate SMILES, sequences, labels
- [ ] Shapes: Print all tensor shapes at each step
- [ ] Loss: Check loss isn't NaN from epoch 1
- [ ] Metrics: Validate using multiple metrics
- [ ] Baseline: Compare to simple baseline (MLP)
- [ ] Data path: DataFrame work stops before the epoch loop
- [ ] Generalization: Cross-validation results?
- [ ] Reproducibility: Can you recreate results?
- [ ] Ablation: Which component matters?
