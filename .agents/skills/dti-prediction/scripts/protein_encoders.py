"""
Protein Encoding Methods for DTI Prediction

This module provides multiple strategies for converting amino acid sequences to feature vectors.
Choose one or combine multiple based on your use case.
"""

import numpy as np


# ============================================================================
# Option 1: One-Hot Encoding (Fixed-Length)
# ============================================================================

def encode_protein_onehot(sequences, max_length=1000):
    """
    Convert protein sequences to one-hot encoding.
    
    Args:
        sequences: List of amino acid sequences
        max_length: Maximum sequence length (pad or truncate to this)
    
    Returns:
        numpy array of shape (n_samples, max_length, 20)
        
    Required: numpy
    """
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    aa_to_idx = {aa: i for i, aa in enumerate(amino_acids)}
    
    encoded = []
    for seq in sequences:
        # Truncate if longer
        seq = seq[:max_length]
        # Pad with X (unknown) if shorter
        seq = seq + 'X' * (max_length - len(seq))
        
        one_hot = np.zeros((max_length, len(amino_acids)))
        for i, aa in enumerate(seq):
            if aa in aa_to_idx:
                one_hot[i, aa_to_idx[aa]] = 1
            # else: leave as zero (unknown amino acid)
        
        encoded.append(one_hot)
    
    return np.array(encoded)


def encode_protein_numeric(sequences, max_length=1000):
    """
    Convert sequences to numeric encoding (0-19 for each amino acid).
    More memory-efficient than one-hot.
    
    Args:
        sequences: List of amino acid sequences
        max_length: Maximum sequence length
    
    Returns:
        numpy array of shape (n_samples, max_length)
        
    Required: numpy
    """
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    aa_to_idx = {aa: i for i, aa in enumerate(amino_acids)}
    
    encoded = []
    for seq in sequences:
        seq = seq[:max_length]
        seq = seq + 'X' * (max_length - len(seq))
        
        numeric = np.array([aa_to_idx.get(aa, 19) for aa in seq])
        encoded.append(numeric)
    
    return np.array(encoded)


# ============================================================================
# Option 2: Position-Specific Scoring Matrix (PSSM)
# ============================================================================

def encode_protein_pssm(pssm_file):
    """
    Load pre-computed PSSM (from PSI-BLAST or HMMER).
    
    Args:
        pssm_file: Path to PSSM file (.pkl, .npy, or .txt)
    
    Returns:
        numpy array of shape (seq_len, 20) or similar
        
    Requires: Pre-computed PSSM files
    """
    if pssm_file.endswith('.pkl'):
        import pickle
        with open(pssm_file, 'rb') as f:
            pssm = pickle.load(f)
    elif pssm_file.endswith('.npy'):
        pssm = np.load(pssm_file)
    else:
        pssm = np.loadtxt(pssm_file)
    
    return pssm


# ============================================================================
# Option 3: Pre-trained Protein Language Models (ESM-2)
# ============================================================================

def encode_protein_esm2(sequences, model_name="esm2_t33_650M_UR50D", pool_method="mean"):
    """
    Encode protein sequences using Facebook's ESM-2 model.
    
    Args:
        sequences: List of amino acid sequences
        model_name: ESM model variant
        pool_method: How to aggregate sequence embeddings ('mean', 'max', 'cls')
    
    Returns:
        numpy array of shape (n_samples, embedding_dim)
        
    Required: pip install fair-esm torch
    
    Note: First call downloads ~500MB model. Requires CUDA for fast inference.
    """
    import torch
    import esm
    
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(model_name)
    batch_converter = alphabet.get_batch_converter()
    
    embeddings = []
    batch_size = 1  # Process one at a time to avoid OOM
    
    for seq in sequences:
        batch_labels, batch_strs, batch_tokens = batch_converter([("seq", seq)])
        
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[33])  # Last layer
        
        token_embeddings = results["representations"][33]  # (1, seq_len+2, 1280)
        # Remove special tokens (BOS and EOS)
        token_embeddings = token_embeddings[0, 1:-1, :].cpu().numpy()
        
        # Pool to fixed-size embedding
        if pool_method == "mean":
            embedding = np.mean(token_embeddings, axis=0)
        elif pool_method == "max":
            embedding = np.max(token_embeddings, axis=0)
        elif pool_method == "cls":
            embedding = token_embeddings[0]  # Use first token as representation
        else:
            embedding = np.mean(token_embeddings, axis=0)
        
        embeddings.append(embedding)
    
    return np.array(embeddings)


def encode_protein_esm2_full(sequences, model_name="esm2_t33_650M_UR50D", pad_to_length=None):
    """
    Get full sequence embeddings from ESM2 (not pooled).
    
    Returns:
        list of numpy arrays with shape (seq_len, 1280)
        
    Use this for sequence-level models (CNN, RNN, Transformer)
    """
    import torch
    import esm
    
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(model_name)
    batch_converter = alphabet.get_batch_converter()
    
    embeddings = []
    
    for seq in sequences:
        batch_labels, batch_strs, batch_tokens = batch_converter([("seq", seq)])
        
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[33])
        
        token_embeddings = results["representations"][33][0, 1:-1, :].cpu().numpy()
        
        if pad_to_length:
            if token_embeddings.shape[0] < pad_to_length:
                pad_width = ((0, pad_to_length - token_embeddings.shape[0]), (0, 0))
                token_embeddings = np.pad(token_embeddings, pad_width, mode='constant')
            else:
                token_embeddings = token_embeddings[:pad_to_length]
        
        embeddings.append(token_embeddings)
    
    return embeddings


# ============================================================================
# Option 4: ProtBERT Pre-trained Model
# ============================================================================

def encode_protein_protbert(sequences, pool_method="mean"):
    """
    Encode protein sequences using ProtBERT.
    
    Args:
        sequences: List of amino acid sequences
        pool_method: How to aggregate ('mean', 'max')
    
    Returns:
        numpy array of shape (n_samples, 1024)
        
    Required: pip install transformers torch
    """
    import torch
    from transformers import AutoTokenizer, AutoModel
    
    model_name = "Rostlab/prot_bert"
    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
    model = AutoModel.from_pretrained(model_name)
    
    embeddings = []
    
    for seq in sequences:
        # ProtBERT expects spaces between amino acids
        seq_spaced = ' '.join(seq)
        
        inputs = tokenizer(seq_spaced, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Get token embeddings
        token_embeddings = outputs.last_hidden_state[0].cpu().numpy()
        
        # Pool
        if pool_method == "mean":
            embedding = np.mean(token_embeddings, axis=0)
        else:
            embedding = np.max(token_embeddings, axis=0)
        
        embeddings.append(embedding)
    
    return np.array(embeddings)


# ============================================================================
# Option 5: Structure-Based Encoding (PDB files)
# ============================================================================

def encode_protein_structure(pdb_file, features_to_extract=['ca_coords', 'angles']):
    """
    Extract structural features from PDB file.
    
    Args:
        pdb_file: Path to PDB file
        features_to_extract: List of features to compute
    
    Returns:
        dict with extracted features
        
    Required: pip install biopython biopandas
    """
    from Bio.PDB import PDBParser, PPBuilder
    import numpy as np
    
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)
    
    result = {}
    
    if 'ca_coords' in features_to_extract:
        ca_coords = []
        ppb = PPBuilder()
        for pp in ppb.build_peptides(structure[0]):
            for res in pp:
                if 'CA' in res:
                    ca_coords.append(res['CA'].get_coord())
        result['ca_coords'] = np.array(ca_coords)
    
    if 'angles' in features_to_extract:
        ppb = PPBuilder()
        angles = []
        for pp in ppb.build_peptides(structure[0]):
            angles.extend(pp.get_phi_psi_list())
        result['angles'] = np.array([(a, b) for a, b in angles if a and b])
    
    return result


# ============================================================================
# Option 6: Hybrid Protein Encoding
# ============================================================================

def encode_protein_hybrid(sequences, include_esm2=True, include_onehot=True):
    """
    Combine multiple protein encoding strategies.
    
    Args:
        sequences: List of amino acid sequences
        include_esm2: Include ESM2 embeddings
        include_onehot: Include one-hot encoding
    
    Returns:
        numpy array of combined features
        
    Required: pip install fair-esm torch
    """
    from sklearn.preprocessing import StandardScaler
    
    features = []
    
    if include_esm2:
        esm2_emb = encode_protein_esm2(sequences, pool_method="mean")
        features.append(esm2_emb)
    
    if include_onehot:
        onehot = encode_protein_onehot(sequences)
        # Mean pool the one-hot encoding
        onehot_mean = np.array([np.mean(oh, axis=0) for oh in onehot])
        features.append(onehot_mean)
    
    # Concatenate all features
    combined = np.concatenate(features, axis=1)
    
    # Normalize
    scaler = StandardScaler()
    combined = scaler.fit_transform(combined)
    
    return combined


# ============================================================================
# Utility Functions
# ============================================================================

def validate_sequences(sequences):
    """Check which sequences contain only valid amino acids"""
    valid_aa = set('ACDEFGHIKLMNPQRSTVWY')
    validity = []
    for seq in sequences:
        is_valid = all(aa in valid_aa for aa in seq.upper())
        validity.append(is_valid)
    
    return np.array(validity)


def get_sequence_stats(sequences):
    """Get statistics about sequence lengths"""
    lengths = [len(seq) for seq in sequences]
    return {
        'min_length': min(lengths),
        'max_length': max(lengths),
        'mean_length': np.mean(lengths),
        'median_length': np.median(lengths),
    }


def get_feature_dimension(encoding_method):
    """Get output dimension for different encoding methods"""
    dimensions = {
        "onehot_1000": 20,  # Per-position (1000, 20)
        "numeric_1000": 1,  # Per-position
        "pssm": 20,  # Per-position
        "esm2_mean": 1280,
        "protbert_mean": 1024,
        "hybrid": 1280 + 20,  # ESM2 + one-hot mean
    }
    return dimensions.get(encoding_method, None)
