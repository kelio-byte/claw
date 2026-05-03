# Troubleshooting Guide

Common problems and solutions when implementing DTI prediction models.

## Data Issues

### Problem: Invalid SMILES Causing Errors
**Symptoms**: `MolFromSmiles returned None`, crashes during encoding

**Diagnosis**:
```python
from rdkit import Chem

invalid_count = 0
for smiles in smiles_list:
    if Chem.MolFromSmiles(smiles) is None:
        invalid_count += 1
        print(f"Invalid: {smiles}")

print(f"Invalid: {invalid_count}/{len(smiles_list)}")
```

**Solutions**:
1. Filter out invalid SMILES
```python
valid_smiles = [s for s in smiles_list if Chem.MolFromSmiles(s) is not None]
```

2. Pad with zeros instead
```python
def encode_safely(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return fingerprint(mol)
    else:
        return np.zeros(2048)
```

---

### Problem: Shape Mismatch in Model
**Symptoms**: `RuntimeError: expected scalar type Float but found Half`

**Diagnosis**:
```python
print(f"Drug shape: {drug_features.shape}")
print(f"Protein shape: {protein_features.shape}")
print(f"Expected drug dim: {model.drug_dim}")
print(f"Expected protein dim: {model.protein_dim}")
```

**Solutions**:
1. Check encoding output dimensions
```python
drug_enc = encode_drug_morgan(smiles)
print(f"Output shape: {drug_enc.shape}")  # Should be (n, 2048)
```

2. Verify model input dimensions match encodings
```python
model = SimpleDTI_MLP(drug_dim=2048, protein_dim=20*1000)
```

---

### Problem: Data Leakage
**Symptoms**: Unrealistically high validation/test performance

**Diagnosis**:
```python
# Check if same samples in train/test
train_ids = set(train_data.index)
test_ids = set(test_data.index)

overlap = train_ids.intersection(test_ids)
if len(overlap) > 0:
    print(f"WARNING: {len(overlap)} samples in both train and test!")
```

**Solutions**:
1. Use stratified split
```python
from sklearn.model_selection import train_test_split

train, test = train_test_split(
    data,
    test_size=0.2,
    random_state=42,
    stratify=data['Label']
)
```

2. Verify truly independent splits

---

## Training Issues

### Problem: Loss is NaN
**Symptoms**: Loss becomes NaN immediately or during training

**Diagnosis**:
```python
# Check batch contents
for drug_batch, protein_batch, label_batch in train_loader:
    print(f"Drug NaN: {np.isnan(drug_batch).any()}")
    print(f"Protein NaN: {np.isnan(protein_batch).any()}")
    print(f"Label NaN: {np.isnan(label_batch).any()}")
    break
```

**Solutions**:
1. Check for invalid encodings
```python
if np.isnan(drug_features).any() or np.isinf(drug_features).any():
    print("Invalid values in features!")
```

2. Reduce learning rate
```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)  # Lower LR
```

3. Normalize features
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
features = scaler.fit_transform(features)
```

---

### Problem: Loss Won't Decrease
**Symptoms**: Loss stuck at constant value or decreases very slowly

**Diagnosis**:
```python
# Plot loss over epochs
import matplotlib.pyplot as plt
plt.plot(training_losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()
```

**Solutions**:
1. Increase learning rate
```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)  # Higher LR
```

2. Check if model is learning at all
```python
pred_before = model(X_train[:10])
# Do one step
loss = criterion(pred_before, y_train[:10])
loss.backward()
optimizer.step()

pred_after = model(X_train[:10])
if torch.allclose(pred_before, pred_after):
    print("Model not learning!")
```

---

### Problem: Out of Memory (OOM)
**Symptoms**: `CUDA out of memory`, `RuntimeError: CUDA out of memory`

**Diagnosis**:
```python
# Check GPU memory before training
print(torch.cuda.memory_allocated() / 1e9, "GB")
print(torch.cuda.max_memory_allocated() / 1e9, "GB")
```

**Solutions**:
1. Reduce batch size
```python
batch_size = 16  # Was 64
loader = DataLoader(dataset, batch_size=batch_size)
```

2. Reduce model size
```python
# Smaller hidden dimensions
model = SimpleDTI_MLP(drug_dim, protein_dim, hidden_dims=[128, 64])
```

3. Use gradient accumulation
```python
accumulation_steps = 4
for batch_idx, (drug, protein, label) in enumerate(loader):
    loss = model(drug, protein)
    loss.backward()
    
    if (batch_idx + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

---

### Problem: Overfitting (Train High, Val Low)
**Symptoms**: Training AUC 0.95, validation AUC 0.70

**Diagnosis**:
```python
# Track both metrics
if train_auc > 0.9 and val_auc < 0.8:
    print(f"Overfitting detected!")
    print(f"Gap: {train_auc - val_auc:.2f}")
```

**Solutions**:
1. Add dropout
```python
model = SimpleDTI_MLP(
    drug_dim, protein_dim,
    hidden_dims=[256, 128, 64],
    dropout=0.5  # Higher dropout
)
```

2. Early stopping
```python
if val_auc < best_val_auc:
    patience += 1
    if patience > 20:
        print("Early stopping")
        break
```

3. L2 regularization
```python
optimizer = torch.optim.Adam(
    model.parameters(),
    weight_decay=1e-4  # Increase from 1e-5
)
```

---

### Problem: Underfitting (Both Train and Val Low)
**Symptoms**: Training AUC 0.65, validation AUC 0.63

**Diagnosis**:
```python
if train_auc < 0.7 and val_auc < 0.7:
    print("Model too simple or not training enough")
```

**Solutions**:
1. Increase model capacity
```python
# Deeper network
hidden_dims = [512, 256, 128, 64]

# Or wider network
hidden_dims = [512, 256]
```

2. Train longer
```python
num_epochs = 100  # Was 50
```

3. Better features
```python
# Use hybrid encoding instead of just Morgan
features = encode_drug_hybrid(smiles, use_morgan=True, use_descriptors=True)
```

---

## Encoding Issues

### Problem: ESM2 Model Loading Fails
**Symptoms**: `FileNotFoundError`, model download fails

**Diagnosis**:
```python
import esm
try:
    model, alphabet = esm.pretrained.load_model_and_alphabet_local("esm2_t33_650M_UR50D")
except Exception as e:
    print(f"Error: {e}")
```

**Solutions**:
1. Download manually
```bash
# Or use transformers instead
pip install transformers
```

2. Use ProtBERT as alternative
```python
from transformers import AutoModel, AutoTokenizer
model = AutoModel.from_pretrained("Rostlab/prot_bert")
```

---

### Problem: SMILES Encoding Very Slow
**Symptoms**: Taking minutes for 1000 SMILES

**Diagnosis**:
```python
import time
start = time.time()
features = encode_drug_morgan(smiles_list)
print(f"Time: {time.time() - start:.2f}s")
```

**Solutions**:
1. Use simpler encoding (Morgan instead of GCN)
```python
# Fast
features = encode_drug_morgan(smiles)

# Slow
features = encode_drug_chemberta(smiles)
```

2. Batch process ESM2
```python
# Process sequences in batches
batch_size = 10
for i in range(0, len(sequences), batch_size):
    batch = sequences[i:i+batch_size]
    embeddings = encode_protein_esm2(batch)
```

---

### Problem: Protein Sequence Too Long
**Symptoms**: `IndexError`, memory issues with full-length sequences

**Diagnosis**:
```python
max_len = max(len(s) for s in sequences)
print(f"Max sequence length: {max_len}")

if max_len > 2000:
    print("Sequences very long")
```

**Solutions**:
1. Truncate sequences
```python
max_length = 1000
sequences_trunc = [s[:max_length] for s in sequences]
```

2. Pool ESM2 embeddings instead of keeping full
```python
# Instead of full sequence embeddings (seq_len, 1280)
# Use pooled: (1280,)
embeddings = encode_protein_esm2(sequences, pool_method="mean")
```

---

## Evaluation Issues

### Problem: Low AUC Despite Good Loss
**Symptoms**: Loss decreasing but AUC stays ~0.5

**Diagnosis**:
```python
# Check if predictions are actually changing
preds = model(X_val)
print(f"Unique predictions: {len(set(preds.round(2)))}")
print(f"Min pred: {preds.min()}, Max: {preds.max()}")

# Check if predictions are just constant
if (preds == preds[0]).all():
    print("Model predicting constant value!")
```

**Solutions**:
1. Check label distribution
```python
n_pos = np.sum(labels == 1)
n_neg = np.sum(labels == 0)
print(f"Pos: {n_pos}, Neg: {n_neg}")

if n_pos < 100 or n_neg < 100:
    print("Too few samples of one class")
```

2. Use weighted loss
```python
pos_weight = n_neg / n_pos
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

---

## Cross-Validation Issues

### Problem: High Variance Between Folds
**Symptoms**: Fold 1 AUC: 0.85, Fold 2: 0.65, Fold 3: 0.72

**Diagnosis**:
```python
auc_scores = [0.85, 0.65, 0.72, 0.78, 0.80]
std_dev = np.std(auc_scores)
if std_dev > 0.1:
    print(f"High variance: {std_dev:.3f}")
```

**Solutions**:
1. Check fold balance
```python
for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
    print(f"Fold {fold_idx}: train={len(train_idx)}, test={len(test_idx)}")
    print(f"  Pos: {np.sum(y[train_idx]==1)}, Neg: {np.sum(y[train_idx]==0)}")
```

2. Use stratified k-fold
```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for train_idx, test_idx in skf.split(X, y):
    pass  # Better balance
```

---

## Performance Benchmarks

### Expected Performance by Configuration

**Fast Baseline**:
```
Morgan (2048) + One-hot (1000, mean) + MLP
Time: 5-10 min (CPU)
AUC: 0.70-0.75
```

**Standard**:
```
Morgan + Descriptors + ESM2 (mean) + Transformer
Time: 30-60 min (GPU)
AUC: 0.80-0.85
```

**Best Performance**:
```
GCN + ESM2 (full) + Multi-head attention
Time: 1-2 hours (GPU)
AUC: 0.85-0.90
```

If your performance is worse than expected, check above troubleshooting section.
