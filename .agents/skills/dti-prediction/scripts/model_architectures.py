"""
Model Architectures for DTI Prediction

This module provides various neural network architectures for learning drug-target interactions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Option 1: Simple Multi-Layer Perceptron (MLP)
# ============================================================================

class SimpleDTI_MLP(nn.Module):
    """
    Basic MLP for DTI prediction.
    Concatenate drug and protein features, pass through fully connected layers.
    
    Suitable for: pooled fixed-size features, smoke tests, weak baselines
    Not the default recommendation when sequence-aware protein modeling is feasible.
    """
    
    def __init__(self, drug_dim, protein_dim, hidden_dims=[256, 128, 64], dropout=0.3):
        """
        Args:
            drug_dim: Dimension of drug features
            protein_dim: Dimension of protein features
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
        """
        super().__init__()
        input_dim = drug_dim + protein_dim
        
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)
    
    def forward(self, drug, protein):
        x = torch.cat([drug, protein], dim=1)
        return torch.sigmoid(self.network(x))


# ============================================================================
# Option 2: CNN-Based Architecture
# ============================================================================

class SimpleDTI_CNN(nn.Module):
    """
    CNN for learning local patterns in sequences.
    
    Drug: MLP encoding
    Protein: Sequence embeddings → 1D CNN → MaxPool
    
    Suitable for: one-hot protein tensors, sequence embeddings, DrugBank-style
    first real baselines when a sequence-aware model is desired.
    """
    
    def __init__(self, drug_dim, protein_seq_len, protein_feature_dim, 
                 hidden_dim=128, dropout=0.3):
        """
        Args:
            drug_dim: Dimension of drug features
            protein_seq_len: Length of protein sequences
            protein_feature_dim: Feature dimension per position
            hidden_dim: Hidden layer dimension
            dropout: Dropout rate
        """
        super().__init__()
        
        # Drug encoder (MLP)
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Protein CNN encoder
        self.protein_conv = nn.Sequential(
            nn.Conv1d(protein_feature_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )
        
        # Fusion and prediction
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + 32, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, drug, protein):
        """
        Args:
            drug: (batch_size, drug_dim)
            protein: (batch_size, protein_seq_len, protein_feature_dim)
        """
        drug_emb = self.drug_encoder(drug)
        protein_emb = self.protein_conv(protein.transpose(1, 2)).squeeze(-1)
        x = torch.cat([drug_emb, protein_emb], dim=1)
        return self.fusion(x)


# ============================================================================
# Option 3: RNN/LSTM-Based Architecture
# ============================================================================

class SimpleDTI_RNN(nn.Module):
    """
    LSTM for learning sequential dependencies in protein sequences.
    
    Drug: MLP encoding
    Protein: Sequence embeddings → BiLSTM → Attention pooling
    
    Suitable for: Sequence embeddings with sequential information
    Training time: 15-25 min on GPU
    Expected AUC: 0.78-0.82
    """
    
    def __init__(self, drug_dim, protein_embedding_dim, rnn_hidden=128, 
                 dropout=0.3, use_attention=True):
        """
        Args:
            drug_dim: Dimension of drug features
            protein_embedding_dim: Feature dimension per protein position
            rnn_hidden: Hidden dimension for RNN
            dropout: Dropout rate
            use_attention: Use attention mechanism
        """
        super().__init__()
        self.use_attention = use_attention
        
        # Drug encoder
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, 128),
            nn.ReLU()
        )
        
        # Protein RNN
        self.protein_rnn = nn.LSTM(
            protein_embedding_dim, 
            rnn_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Attention mechanism
        if use_attention:
            self.attention = nn.Linear(rnn_hidden * 2, 1)
        
        # Fusion and prediction
        self.fusion = nn.Sequential(
            nn.Linear(128 + rnn_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, drug, protein):
        """
        Args:
            drug: (batch_size, drug_dim)
            protein: (batch_size, seq_len, protein_embedding_dim)
        """
        drug_emb = self.drug_encoder(drug)
        
        # Protein RNN
        protein_out, _ = self.protein_rnn(protein)  # (batch, seq_len, hidden*2)
        
        # Attention
        if self.use_attention:
            attn_scores = self.attention(protein_out)  # (batch, seq_len, 1)
            attn_weights = F.softmax(attn_scores, dim=1)
            protein_emb = (protein_out * attn_weights).sum(dim=1)
        else:
            protein_emb = protein_out[:, -1, :]  # Use last hidden state
        
        x = torch.cat([drug_emb, protein_emb], dim=1)
        return self.fusion(x)


# ============================================================================
# Option 4: Transformer/Attention-Based Architecture
# ============================================================================

class SimpleDTI_Transformer(nn.Module):
    """
    Transformer with cross-attention between drug and protein.
    
    Suitable for: State-of-the-art performance, complex DTI patterns
    Training time: 30-60 min on GPU
    Expected AUC: 0.82-0.88
    """
    
    def __init__(self, drug_dim, protein_dim, embed_dim=256, n_heads=8, 
                 dropout=0.3):
        """
        Args:
            drug_dim: Dimension of drug features
            protein_dim: Dimension of protein features
            embed_dim: Embedding dimension for attention
            n_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        
        # Project inputs to embedding dimension
        self.drug_encoder = nn.Linear(drug_dim, embed_dim)
        self.protein_encoder = nn.Linear(protein_dim, embed_dim)
        
        # Cross-attention layers
        self.cross_attention = nn.MultiheadAttention(
            embed_dim, n_heads, batch_first=True, dropout=dropout
        )
        
        # Self-attention for final representation
        self.self_attention = nn.MultiheadAttention(
            embed_dim, n_heads, batch_first=True, dropout=dropout
        )
        
        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, drug, protein):
        """
        Args:
            drug: (batch_size, drug_dim)
            protein: (batch_size, protein_dim) or (batch_size, seq_len, protein_dim)
        """
        # Encode
        drug_emb = self.drug_encoder(drug).unsqueeze(1)  # (batch, 1, embed_dim)
        
        # Handle protein input (could be 2D or 3D)
        if protein.dim() == 2:
            protein_emb = self.protein_encoder(protein).unsqueeze(1)
        else:
            protein_emb = self.protein_encoder(protein)
        
        # Cross-attention: protein attends to drug
        attn_out, _ = self.cross_attention(protein_emb, drug_emb, drug_emb)
        
        # Concatenate and predict
        if attn_out.dim() == 3:
            attn_out = attn_out.mean(dim=1)  # Aggregate sequence dimension
        if drug_emb.dim() == 3:
            drug_emb = drug_emb.squeeze(1)
        
        x = torch.cat([drug_emb, attn_out], dim=1)
        return self.predictor(x)


# ============================================================================
# Option 5: Graph Neural Network (GCN) for Molecular Graphs
# ============================================================================

class SimpleDTI_GCN(nn.Module):
    """
    Graph Convolutional Network for drug molecules + MLP for protein.
    
    Drug: Molecular graph → GCN → Graph pooling
    Protein: Features → MLP
    
    Suitable for: Using molecular structure information
    Training time: 45-90 min on GPU
    Expected AUC: 0.80-0.85
    
    Required: pip install torch-geometric
    """
    
    def __init__(self, protein_dim, gnn_hidden=64, dropout=0.3):
        """
        Args:
            protein_dim: Dimension of protein features
            gnn_hidden: Hidden dimension for GCN layers
            dropout: Dropout rate
        """
        super().__init__()
        
        try:
            from torch_geometric.nn import GCNConv, global_mean_pool
            self.GCNConv = GCNConv
            self.global_mean_pool = global_mean_pool
        except ImportError:
            raise ImportError("torch_geometric is required for GCN models")
        
        # Drug encoder (GCN)
        self.conv1 = GCNConv(10, gnn_hidden)
        self.conv2 = GCNConv(gnn_hidden, 128)
        
        # Protein encoder
        self.protein_encoder = nn.Sequential(
            nn.Linear(protein_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Fusion predictor
        self.predictor = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, drug_graphs, protein_features):
        """
        Args:
            drug_graphs: torch_geometric.data.Batch or Data object
            protein_features: (batch_size, protein_dim) or list of arrays
        """
        # Drug graph encoding
        x, edge_index = drug_graphs.x, drug_graphs.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        
        # Global pooling
        drug_emb = self.global_mean_pool(x, drug_graphs.batch)
        
        # Protein encoding
        if isinstance(protein_features, list):
            protein_features = torch.stack(protein_features)
        protein_emb = self.protein_encoder(protein_features)
        
        # Combine and predict
        combined = torch.cat([drug_emb, protein_emb], dim=1)
        return self.predictor(combined)


# ============================================================================
# Utility Functions
# ============================================================================

def count_parameters(model):
    """Count total trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model):
    """Estimate model size in MB"""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    return (param_size + buffer_size) / 1024 / 1024
