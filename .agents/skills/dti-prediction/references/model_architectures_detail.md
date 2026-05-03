# Model Architectures - Detailed Guide

This document provides comprehensive details for each model architecture.

## Architecture Comparison

| Architecture | Speed | Capacity | Interpretability | Best For |
|---|---|---|---|---|
| MLP | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | Baselines, fingerprints |
| CNN | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | Local patterns, sequences |
| RNN/LSTM | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | Sequential dependencies |
| Transformer | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | Complex patterns, SOTA |
| GCN | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | Molecular structure |

---

## 1. Multi-Layer Perceptron (MLP)

### When to Use
- Starting with simple baseline
- Drug features already extracted (fingerprints, descriptors)
- Limited compute resources
- High-dimensional features

### Architecture
```
[Drug Features] --|
                  |--[Concat]--[Dense(256)]--[ReLU]--[Dropout]--
[Protein Features]-|           --[Dense(128)]--[ReLU]--[Dropout]--
                               --[Dense(64)]--[ReLU]--[Dropout]--
                               --[Dense(1)]--[Sigmoid]--[Output]
```

### Advantages
✅ Very fast training (5-10 min on CPU)
✅ Easy to implement and debug
✅ Low memory requirements
✅ Good for baseline comparison

### Disadvantages
❌ Limited capacity for complex patterns
❌ Cannot learn representations (needs pre-computed features)
❌ No attention to important features

### Hyperparameter Tuning
```python
# Hidden dimensions
hidden_dims = [256, 128, 64]  # Typical
hidden_dims = [512, 256]      # Deeper
hidden_dims = [1024]          # Wider

# Dropout
dropout = 0.3  # Standard
dropout = 0.5  # More regularization

# Learning rate
lr = 1e-3      # Default
lr = 1e-2      # Faster learning
lr = 1e-4      # Slower, more stable
```

### Expected Performance
- Training time: 5-10 minutes on CPU
- Validation AUC: 0.70-0.75
- Best for: Morgan fingerprints + one-hot protein encoding

---

## 2. Convolutional Neural Network (CNN)

### When to Use
- Protein sequences available (not just vectors)
- Learning local sequence patterns important
- Sequence embeddings (ESM2, ProtBERT)
- Need moderate complexity

### Architecture
```
[Drug Features]
    |
    +--[MLP Encoder]--+
                      |
                   [Concat]
                      |
[Protein Sequence]
    |
    +--[Conv1D(64, k=3)]--[ReLU]--[MaxPool]--
       [Conv1D(32, k=3)]--[ReLU]--[AdaptiveMaxPool]--[Flatten]--+
```

### How It Works
1. **Drug**: MLP encodes fixed features
2. **Protein**: 1D CNNs learn local patterns (k=3 looks at 3 consecutive positions)
3. **Fusion**: Concatenate and predict

### Advantages
✅ Learns local patterns in sequences
✅ Moderate training time (10-20 min on GPU)
✅ Fewer parameters than RNN
✅ Parallelizable (fast on GPU)

### Disadvantages
❌ Limited receptive field (depends on kernel size)
❌ May need many layers for long sequences
❌ Harder to capture long-range dependencies

### Hyperparameter Tuning
```python
# Kernel sizes
kernel_sizes = [3]           # Small patterns
kernel_sizes = [3, 5, 7]     # Multi-scale (parallel CNNs)

# Number of filters
filters = [64, 32]           # Typical
filters = [128, 64, 32]      # More capacity

# Pooling
MaxPool(2)                   # Aggressive
AdaptiveMaxPool(1)           # Single value

# Dilation
Conv1d(..., dilation=2)      # Skip every other position
```

### Architecture Variants

**Multi-scale CNN**:
```python
# Process sequence at different scales simultaneously
conv1 = Conv1d(64, kernel_size=3)
conv2 = Conv1d(64, kernel_size=5)
conv3 = Conv1d(64, kernel_size=7)
# Concatenate outputs
```

### Expected Performance
- Training time: 10-20 minutes on GPU
- Validation AUC: 0.75-0.80
- Best for: ESM2 embeddings, moderate sequences

---

## 3. RNN / LSTM / GRU

### When to Use
- Sequence length variable
- Sequential dependencies important
- Bidirectional context useful
- Attention mechanism wanted

### Architecture
```
[Drug Features]
    |
    +--[MLP Encoder]--+
                      |
                   [Concat]
                      |
[Protein Sequence]--[BiLSTM(2 layers)]--[Attention]--[Flatten]--+
```

### RNN Variants

**LSTM** (Long Short-Term Memory):
- Gates: Input, Forget, Output
- Better at long-term dependencies
- More parameters
- Recommended default

**GRU** (Gated Recurrent Unit):
- Simpler than LSTM
- Fewer parameters
- Similar performance
- Slightly faster

### Attention Mechanism
```python
# Compute attention scores
scores = W @ protein_outputs  # (batch, seq_len, 1)
weights = softmax(scores)

# Weighted average
output = sum(weights * protein_outputs)  # Focuses on important positions
```

**Benefits**:
- Interpretability (see which positions matter)
- Better performance
- Handles variable lengths

### Advantages
✅ Captures sequential dependencies
✅ Handles variable-length sequences
✅ Bidirectional context
✅ Attention provides interpretability

### Disadvantages
❌ Slower training than CNN
❌ More parameters (risk of overfitting)
❌ Harder to parallelize
❌ Vanishing gradient issues possible

### Hyperparameter Tuning
```python
# LSTM layers
num_layers = 1    # Shallow
num_layers = 2    # Typical
num_layers = 3    # Deep (risk overfitting)

# Hidden dimensions
hidden_size = 128  # Small
hidden_size = 256  # Medium
hidden_size = 512  # Large (more memory)

# Bidirectional
bidirectional = True   # Process left-to-right and right-to-left

# Dropout
dropout = 0.3      # Standard
dropout = 0.5      # Heavy regularization (slower)
```

### Expected Performance
- Training time: 15-25 minutes on GPU
- Validation AUC: 0.78-0.82
- Best for: Variable-length sequences, attention important

---

## 4. Transformer / Attention-Based

### When to Use
- State-of-the-art performance needed
- Complex DTI patterns
- Computational budget available
- GPU required

### Architecture
```
[Drug Features]          [Protein Features]
      |                        |
    [MLP]                    [MLP]
      |                        |
   [Embed]                   [Embed]
      |                        |
   1×256                    1×256
      |
      +--[Cross-Attention]--+
                |
          [Concat]
             |
       [Dense Layers]
             |
          [Output]
```

### How It Works
1. **Project** inputs to embedding space
2. **Cross-attention**: Protein learns to attend to drug representation
3. **Self-attention**: Aggregate information
4. **Predict** using combined representation

### Key Components

**Multi-head Attention**:
```python
# n_heads = 8 (typical)
# Each head focuses on different aspects
# Results combined: better representation
```

**Advantages**:
- Parallel heads capture different patterns
- Better than single attention
- Recommended: 4-8 heads

### Advantages
✅ State-of-the-art performance
✅ Excellent for complex patterns
✅ Parallel computation (fast on GPU)
✅ Multiple attention heads

### Disadvantages
❌ Requires more data
❌ Longer training time
❌ Requires GPU
❌ Less interpretable

### Hyperparameter Tuning
```python
# Embedding dimension
embed_dim = 256    # Typical
embed_dim = 512    # More capacity

# Number of heads
n_heads = 4        # 256/4 = 64 per head
n_heads = 8        # 256/8 = 32 per head
# Rule: embed_dim % n_heads == 0

# Attention layers
num_layers = 1     # Single attention
num_layers = 2     # Stacked attention

# Dropout
attention_dropout = 0.1  # Usually lower than dense
```

### Expected Performance
- Training time: 30-60 minutes on GPU
- Validation AUC: 0.82-0.88
- Best for: Complex interactions, best performance

---

## 5. Graph Neural Network (GCN)

### When to Use
- Molecular structure important
- Using molecular graphs
- Interpretability valued
- Moderate compute budget

### Architecture
```
[SMILES]--[→ Graph]--[GCN Layer 1]--[ReLU]--
                     [GCN Layer 2]--[Pooling]--[128-dim]--+
                                                           |--[Predict]
[Protein Features]--[MLP Encoder]--[128-dim]--+
```

### How It Works
1. **Convert SMILES to graph**: Atoms as nodes, bonds as edges
2. **Node features**: Atomic properties (number, degree, charge)
3. **GCN layers**: Message passing between connected atoms
4. **Global pooling**: Aggregate to fixed-size vector
5. **Fusion**: Combine with protein representation

### Graph Representation
```python
# Node features: [atomic_number, degree, formal_charge, aromatic, ...]
# Edge index: [[from_atoms], [to_atoms]] - undirected bonds
# Example: Benzene ring
#   Node 0 --(bond)-- Node 1
#   Node 1 --(bond)-- Node 2
#   etc.
```

### Pooling Strategies

**Global Mean Pooling**:
```python
# Average all node embeddings
pool = mean(node_embeddings)  # Default, recommended
```

**Global Max Pooling**:
```python
# Maximum value per dimension
pool = max(node_embeddings)  # Emphasize important atoms
```

### Advantages
✅ Preserves molecular structure
✅ End-to-end learnable
✅ Interpretable (attention on atoms)
✅ Good middle ground

### Disadvantages
❌ Variable graph sizes (batching complex)
❌ More preprocessing needed
❌ Requires torch-geometric library
❌ Slower than fingerprints

### Hyperparameter Tuning
```python
# GCN layers
num_conv_layers = 2   # Typical
num_conv_layers = 3   # Deeper

# Hidden dimensions
hidden_dim = 64       # Small
hidden_dim = 128      # Medium
hidden_dim = 256      # Large

# Activation functions
activation = ReLU()   # Standard
activation = ELU()    # Smoother
activation = GELU()   # Often better

# Node features
# Atomic number + Degree + Charge + Aromatic: 5 features minimal
# Can add: Total neighbors, H count, ring membership: 8+ features
```

### Expected Performance
- Training time: 45-90 minutes on GPU
- Validation AUC: 0.80-0.85
- Best for: Structure-aware models, interpretability

---

## Architecture Selection Decision Tree

```
Start
  |
  +-- Have pre-computed features (fingerprints)?
  |    YES --> Use MLP (fast baseline)
  |    NO  --> Continue
  |
  +-- Need to finish quickly?
       YES --> Use CNN (good speed/quality tradeoff)
       NO  --> Continue
       |
       +-- Variable-length sequences?
            YES --> Use LSTM with attention
            NO  --> Continue
                   |
                   +-- Molecular structure important?
                        YES --> Use GCN
                        NO  --> Use Transformer (best performance)
```

---

## Common Issues & Solutions

### Model is underfitting
- Increase model capacity (hidden dims, more layers)
- Try more complex architecture (CNN → LSTM → Transformer)
- Train longer (more epochs)
- Lower dropout

### Model is overfitting
- Increase dropout (0.3 → 0.5)
- Add L2 regularization
- Use early stopping
- Reduce model capacity
- More data or data augmentation

### Training is too slow
- Use simpler architecture (MLP → CNN)
- Reduce batch size carefully
- Use mixed precision training
- Fewer layers

### GPU out of memory
- Reduce batch size
- Reduce max sequence length
- Reduce model hidden dimensions
- Use gradient accumulation
