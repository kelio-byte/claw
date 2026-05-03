# Recommended Combinations & Quick Start

This document provides proven combinations for different use cases.

## Three Starter Kits

### 1. Smoke Test Only (5-10 min on CPU)

**When to use**: Verifying data flow, tensor shapes, checkpointing, and metrics

**Stack**:
```python
# Drug encoding
drug_features = encode_drug_morgan(smiles, radius=2, n_bits=2048)
drug_dim = 2048

# Protein encoding
protein_features = encode_protein_onehot(sequences, max_length=1000)
# Mean pool for fixed size
protein_features_pooled = np.mean(protein_features, axis=1)
protein_dim = 20

# Model
from model_architectures import SimpleDTI_MLP
model = SimpleDTI_MLP(drug_dim=2048, protein_dim=20, hidden_dims=[256, 128, 64])

# Training inputs must already be split and tensorized
from training_template import DTITrainer, build_array_loader

train_loader = build_array_loader(train_drug, train_protein, y_train, batch_size=256, shuffle=True)
val_loader = build_array_loader(val_drug, val_protein, y_val, batch_size=256, shuffle=False)

trainer = DTITrainer(model, learning_rate=1e-3)
trainer.set_loaders(train_loader, val_loader)
trainer.train(num_epochs=5, early_stopping_patience=2)
```

**Expected use**: smoke testing only
**Strengths**: Fast, simple, catches pipeline bugs
**Limitations**: Usually too weak for a meaningful DrugBank benchmark

---

### 2. DrugBank Default Baseline (CPU/GPU)

**When to use**: First benchmark you would actually report

**Stack**:
```python
# Drug encoding: Morgan fingerprint
drug_features = encode_drug_morgan(smiles, radius=2, n_bits=2048)
drug_dim = 2048

# Protein encoding: one-hot sequence tensor
protein_features = encode_protein_onehot(sequences, max_length=1000)
protein_seq_len = protein_features.shape[1]
protein_feature_dim = protein_features.shape[2]

# Model: CNN over protein sequence + MLP drug branch
from model_architectures import SimpleDTI_CNN
model = SimpleDTI_CNN(
    drug_dim=drug_dim,
    protein_seq_len=protein_seq_len,
    protein_feature_dim=protein_feature_dim,
    hidden_dim=256,
)

# Training
# - keep DataFrame only for loading / validation
# - encode once per split
# - wrap arrays in DataLoader
# - use 30-80 epochs with early stopping
```

**Expected behavior**: noticeably stronger than pooled one-hot + MLP
**Strengths**: sequence-aware, no external model download, solid first benchmark
**Trade-offs**: slower than MLP, more memory than pooled features

---

### 3. Stronger GPU Baseline (30-120 min on GPU)

**When to use**: You want a stronger starting point and GPU is available

**Stack**:
```python
# Drug encoding: Morgan + descriptors
drug_features = encode_drug_hybrid(smiles, use_morgan=True, use_descriptors=True)

# Protein encoding: ESM2 pooled embeddings
protein_features = encode_protein_esm2(
    sequences,
    model_name="esm2_t33_650M_UR50D",
    pool_method="mean",
)

# Scale each component with train statistics only

# Model: Transformer over pooled representations
from model_architectures import SimpleDTI_Transformer
model = SimpleDTI_Transformer(
    drug_dim=drug_features.shape[1],
    protein_dim=protein_features.shape[1],
    embed_dim=256,
    n_heads=8,
)

# Training: 20-60 epochs + early stopping
```

**Strengths**: strong fixed-size representation baseline
**Trade-offs**: model downloads, GPU memory, more setup

---

## Recommended Combinations Table

| Use Case | Drug Encoding | Protein Encoding | Model | AUC | Time |
|----------|---|---|---|---|---|
| Smoke / debug | Morgan | One-hot pooled | MLP | low baseline | 5m (CPU) |
| DrugBank default | Morgan | One-hot sequence | CNN | medium baseline | 20-60m |
| Stronger GPU | Morgan+Desc | ESM2 mean | Transformer | stronger baseline | 45-120m |
| Research | GCN | ESM2 full | GCN+Transformer | strongest | 90m+ |
| Interpretable | Descriptors | PSSM | LSTM+Attention | 0.75-0.80 | 30m (GPU) |
| Small data | Morgan | ESM2 | MLP | 0.70-0.78 | 10m (GPU) |
| Large data | ChemBERTa | ESM2 | Transformer | 0.85-0.88 | 120m (GPU) |

---

## Quick Start Examples

### Example 1: Minimal Setup
```python
from drug_encoders import encode_drug_morgan
from protein_encoders import encode_protein_onehot
from model_architectures import SimpleDTI_MLP
from training_template import DTITrainer, build_array_loader
import numpy as np

# Load your already-split data
train_smiles, train_sequences, y_train = load_train_data()
val_smiles, val_sequences, y_val = load_val_data()

# Encode
train_drug = encode_drug_morgan(train_smiles)
val_drug = encode_drug_morgan(val_smiles)
train_prot = np.mean(encode_protein_onehot(train_sequences), axis=1)
val_prot = np.mean(encode_protein_onehot(val_sequences), axis=1)

# Train
model = SimpleDTI_MLP(2048, 20)
trainer = DTITrainer(model)
trainer.set_loaders(
    build_array_loader(train_drug, train_prot, y_train, batch_size=256, shuffle=True),
    build_array_loader(val_drug, val_prot, y_val, batch_size=256, shuffle=False),
)
trainer.train(num_epochs=5, early_stopping_patience=2)
```

### Example 2: DrugBank Default Baseline
```python
import numpy as np
from training_template import DTITrainer, build_array_loader, evaluate_on_test_set
from drug_encoders import encode_drug_morgan
from protein_encoders import encode_protein_onehot
from model_architectures import SimpleDTI_CNN

# Load DrugBank data
# Reuse the helper from dataloader-datasets/scripts/load_single_fold.py
from load_single_fold import load_fold

train_df = load_fold(fold=0, split="train")
val_df = load_fold(fold=0, split="val")
test_df = load_fold(fold=0, split="test")

# If val duplicates test for the current dataset, create an internal val split

# Encode once per split
drug_train = encode_drug_morgan(train_df["SMILES"].astype(str).tolist())
drug_val = encode_drug_morgan(val_df["SMILES"].astype(str).tolist())
drug_test = encode_drug_morgan(test_df["SMILES"].astype(str).tolist())

protein_train = encode_protein_onehot(train_df["Target Sequence"].astype(str).tolist(), max_length=1000)
protein_val = encode_protein_onehot(val_df["Target Sequence"].astype(str).tolist(), max_length=1000)
protein_test = encode_protein_onehot(test_df["Target Sequence"].astype(str).tolist(), max_length=1000)

y_train = train_df["Label"].to_numpy()
y_val = val_df["Label"].to_numpy()
y_test = test_df["Label"].to_numpy()

# Train & evaluate
model = SimpleDTI_CNN(
    drug_dim=drug_train.shape[1],
    protein_seq_len=protein_train.shape[1],
    protein_feature_dim=protein_train.shape[2],
    hidden_dim=256,
)
trainer = DTITrainer(model)
trainer.set_loaders(
    build_array_loader(drug_train, protein_train, y_train, batch_size=64, shuffle=True),
    build_array_loader(drug_val, protein_val, y_val, batch_size=64, shuffle=False),
)

pos_weight = trainer.handle_imbalanced_data(y_train)
trainer.train(num_epochs=50, pos_weight=pos_weight, early_stopping_patience=10)

results = evaluate_on_test_set(trainer.model, drug_test, protein_test, y_test)
print(f"Test AUC: {results['auroc']:.4f}")
```

### Example 3: Full Cross-Validation
```python
# Iterate over provided fold directories.
# Treat each fold directory as one complete experiment split.
# Do not concatenate train.csv from the other folds.
```

---

## Feature Combinations Cheat Sheet

### If you have limited compute:
✓ Morgan fingerprints (fast)
✓ One-hot protein encoding (simple)
✓ MLP model (minimal parameters)

### If you want best accuracy:
✓ Multiple drug encodings (Morgan + Descriptors)
✓ ESM2 protein embeddings (SOTA)
✓ Transformer architecture (high capacity)

### If you need interpretability:
✓ Molecular descriptors (chemically meaningful)
✓ PSSM or domain features (biologically meaningful)
✓ Attention mechanisms (see important parts)

### If sequences are very long (>2000):
✓ ESM2 mean pooling (compress before model)
✓ CNN architecture (efficient for sequences)
✓ Skip full GCN (graphs harder with long input)

### If dealing with noisy data:
✓ Hybrid encodings (multiple views)
✓ High dropout (0.5)
✓ L2 regularization (weight_decay=1e-4)

---

## Common Pitfalls to Avoid

1. ❌ Keeping `DataFrame` operations inside the training loop → Convert once to arrays/tensors
2. ❌ Concatenating DrugBank `train.csv` from other folds → Use the current fold only
3. ❌ Training on full data then evaluating on same data → Use proper split
4. ❌ Treating MLP as the default DrugBank benchmark → Prefer sequence-aware models
5. ❌ Not normalizing continuous features → Always normalize
6. ❌ Not handling class imbalance → Use pos_weight in loss
7. ❌ LR too high/low → Try 1e-3 as default
8. ❌ Batch size too large → Start with 32-64 for sequence models
9. ❌ No early stopping → Prevents overfitting
10. ❌ Comparing to baseline without variance → Report mean ± std

---

## Decision Tree for Your Project

```
Start: I want to implement DTI prediction
  |
  ├─ How much time do I have?
  │   ├─ < 30 min → Use Smoke Test Only
  │   ├─ 30-120 min → Use DrugBank Default Baseline
  │   └─ More + GPU → Use Stronger GPU Baseline
  │
  └─ Do I have GPU?
      ├─ No → Use Morgan + sequence one-hot + CNN if memory allows
      └─ Yes → Consider ESM2 + Transformer / RNN / CNN
```

---

## Validation Checklist

Before running full training:
- [ ] Data has no NaN or inf values
- [ ] SMILES are valid (> 95% pass validation)
- [ ] Sequences have reasonable length (mean ~500)
- [ ] Labels are binary (0 or 1)
- [ ] Train/val/test don't overlap
- [ ] Features normalized properly
- [ ] Model runs without shape errors
- [ ] Loss decreases on first epoch
- [ ] Validation metrics improve

If any fail, troubleshoot before full training.
