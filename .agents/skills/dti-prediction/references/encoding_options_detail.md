# Encoding Options - Detailed Guide

This document provides comprehensive details for each encoding option.

## Drug Encoding Options

### 1. Morgan Fingerprints

**What**: Fixed-length binary/count vectors representing molecular structure
**Output shape**: (n_samples, 2048)

**Pros**:
- Very fast computation
- Memory efficient
- Widely used baseline
- Fingerprints are interpretable
- Good starting point

**Cons**:
- Loses 3D structural information
- Fixed length may not capture all patterns
- No learned representations

**Parameters**:
- `radius`: 2-3 typical (higher = more specific patterns)
- `n_bits`: 2048 standard (larger = finer granularity, more memory)

**Use when**: Starting with baseline, need speed, have limited compute

**Required imports**:
```python
from rdkit import Chem
from rdkit.Chem import AllChem
```

---

### 2. RDKit Molecular Descriptors

**What**: Chemical properties extracted from molecular structure
**Output shape**: (n_samples, 200+)

**Descriptors include**:
- Molecular weight (MW)
- LogP (partition coefficient)
- Number of H-bond donors/acceptors
- Rotatable bonds
- Topological features
- etc.

**Pros**:
- Chemically meaningful
- Lightweight representation
- Easy to interpret
- Fast computation

**Cons**:
- May lose important structural patterns
- Descriptors have different scales (need normalization)
- Limited to chemical properties only

**Use when**: Want interpretable features, chemistry knowledge matters, need speed

**Required imports**:
```python
from rdkit.Chem import Descriptors
```

---

### 3. Graph Convolutional Networks (GCN)

**What**: Represent molecule as graph, learn node/edge representations
**Output shape**: Variable (can be pooled to fixed size)

**Graph components**:
- **Nodes**: Atoms with features (atomic number, degree, charge, etc.)
- **Edges**: Bonds between atoms

**Pros**:
- Preserves molecular 3D structure
- End-to-end learnable
- Captures complex patterns
- Interpretable graph attention

**Cons**:
- More complex to implement
- Variable graph sizes (need padding/batching)
- Slower training than fingerprints
- Requires graph-specific libraries

**Typical workflow**:
1. Convert SMILES → molecular graph
2. Embed atoms with learned features
3. Aggregate through GCN layers
4. Pool to fixed-size vector

**Use when**: Structure information important, have GPU, model interpretability desired

**Required imports**:
```python
import torch_geometric
from rdkit import Chem
```

---

### 4. Pre-trained Molecular Embeddings (ChemBERTa, MolBERT)

**What**: Transformer models pre-trained on large molecule databases
**Output shape**: (n_samples, 384-768)

**Models available**:
- ChemBERTa-77M: ~500MB, fast
- ChemBERTa-355M: ~1.4GB, slow but better
- MolBERT: Alternative option

**Pros**:
- State-of-the-art representations
- Transfer learning benefits
- Pre-trained on millions of molecules
- Better generalization

**Cons**:
- Slower inference
- Requires model download (500MB+)
- GPU memory intensive
- Less interpretable than fingerprints

**First use**: Downloads ~500MB model, may take 5+ minutes

**Use when**: Need best performance, have GPU, data similar to pre-training corpus

**Required imports**:
```python
from transformers import AutoTokenizer, AutoModel
```

---

### 5. Hybrid Drug Encoding

**What**: Combine multiple encoding methods
**Output shape**: (n_samples, combined_dim)

**Common combinations**:
- Morgan + Descriptors: 2048 + 200 = 2248
- Morgan + ChemBERTa: 2048 + 384 = 2432

**Pros**:
- Capture multiple aspects of structure
- Often better performance
- Flexibility in weighting importance

**Cons**:
- Higher dimensionality
- More preprocessing code
- Longer feature extraction time
- May need dimensionality reduction

**Best practices**:
- Normalize each component separately
- Consider feature selection / PCA
- Weighted concatenation (different importance)

**Use when**: Want robust representations, have compute resources, not too concerned about interpretability

---

## Protein Encoding Options

### 1. One-Hot Encoding

**What**: Convert sequences to binary vectors (one 1 per amino acid)
**Output shape**: (n_samples, max_length, 20)

**Standard amino acids**: 20 (A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y)

**Pros**:
- Simple, fast
- Compatible with all models
- No external dependencies
- Deterministic

**Cons**:
- Memory intensive for long sequences
- No semantic information
- Loses evolutionary information
- Padding creates artificial signal

**Max_length considerations**:
- Too short: truncates information
- Too long: wasted padding
- Typical: 1000-2000 for drug targets

**Use when**: Want simplicity, have limited resources, sequence length consistent

---

### 2. Position-Specific Scoring Matrix (PSSM)

**What**: Evolutionary information from multiple sequence alignment
**Output shape**: (seq_len, 20)

**How it works**:
1. Query sequence against protein database (PSI-BLAST)
2. Generate multiple sequence alignment
3. Calculate PSSM scores for each position

**Pros**:
- Rich evolutionary context
- Better generalization
- Captures functional domains
- Proven effective in bioinformatics

**Cons**:
- Expensive to pre-compute
- Requires database (UniProt, PDB)
- Difficult to implement from scratch
- Variable sequence lengths

**Pre-computation**:
- One-time cost per sequence
- Store as .pkl or .npy files
- Reuse across projects

**Use when**: Evolutionary information important, computational budget available, sequences from real proteins

---

### 3. Pre-trained Protein Language Models (ESM-2)

**What**: Transformer models trained on billions of protein sequences
**Output shape**: (n_samples, 1280) if pooled, or (n_samples, seq_len, 1280) if full

**Available models**:
- ESM2_t6: Tiny, fast (~6M parameters)
- ESM2_t12: Small (~34M parameters)
- ESM2_t33: Medium, recommended (~650M parameters)
- ESM2_t36: Large (~15B parameters)

**Pros**:
- State-of-the-art representations
- Captures functional information
- Transfer learning benefits
- Handles variable lengths

**Cons**:
- Requires GPU for reasonable speed
- Memory intensive (especially large models)
- First inference slow (model loading)
- Less interpretable

**Pooling strategies**:
- Mean pooling: Average all positions
- Max pooling: Maximum value per dimension
- CLS token: First token representation

**Use when**: Best performance needed, GPU available, proteins from unknown organisms

**Required imports**:
```python
import fair-esm
```

---

### 4. ProtBERT

**What**: BERT-style protein language model
**Output shape**: (n_samples, 1024)

**Training**:
- Trained on BFD (clustered UniProt)
- ~100M sequences
- Different from ESM-2

**Pros**:
- Good performance
- Smaller than ESM-2 large
- Faster inference than ESM-2-15B

**Cons**:
- Requires proper spacing (spaces between AAs)
- Slightly less studied than ESM-2
- Fixed max length of 512

**Use when**: Alternative to ESM-2, want slightly different representation

---

### 5. Structure-Based Encoding

**What**: Extract 3D structural features from PDB files
**Output shape**: Depends on features (3D coordinates, angles, etc.)

**Possible features**:
- CA (alpha carbon) coordinates
- Phi-psi angles (backbone geometry)
- Distance matrices
- Secondary structure

**Pros**:
- Uses true 3D structure
- Physically meaningful
- Captures geometry

**Cons**:
- Requires PDB files (not available for all)
- More complex preprocessing
- Variable structure quality
- Alignment-dependent

**Use when**: 3D structure available/important, willing to handle complexity

---

### 6. Hybrid Protein Encoding

**What**: Combine multiple encoding strategies
**Common combinations**:
- ESM2 mean pooled + one-hot: 1280 + 20 = 1300
- ESM2 + PSSM: 1280 + 20 = 1300

**Pros**:
- Capture multiple information types
- Often better than single methods

**Cons**:
- Higher computation time
- More preprocessing code
- May need feature selection

---

## Encoding Dimension Reference

### Drug Encodings
| Method | Dimension | Speed | Memory | Interpretability |
|--------|-----------|-------|--------|------------------|
| Morgan 2048 | 2048 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| Morgan 1024 | 1024 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Descriptors | ~200 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| GCN | Variable | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| ChemBERTa | 384-768 | ⭐⭐ | ⭐⭐ | ⭐ |

### Protein Encodings
| Method | Dimension | Speed | Memory | Interpretability |
|--------|-----------|-------|--------|------------------|
| One-hot | (seq_len, 20) | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐ |
| One-hot mean | 20 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐ |
| PSSM | (seq_len, 20) | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| ESM2 mean | 1280 | ⭐⭐ | ⭐⭐ | ⭐⭐ |
| ESM2 full | (seq_len, 1280) | ⭐⭐ | ⭐ | ⭐⭐ |
| ProtBERT | 1024 | ⭐⭐ | ⭐⭐ | ⭐ |

---

## Quick Selection Guide

**Starting out?** → Morgan + One-hot
**Want best baseline?** → Morgan + Descriptors + ESM2 mean
**Need interpretability?** → Descriptors + PSSM
**Maximum performance?** → ChemBERTa + ESM2 (full) + GCN
**Limited compute?** → Morgan + One-hot
**GPU available?** → Use any
