"""
Drug Encoding Methods for DTI Prediction

This module provides multiple strategies for converting SMILES to feature vectors.
Choose one or combine multiple based on your use case.
"""

import numpy as np
import pandas as pd


# ============================================================================
# Option 1: Morgan Fingerprints (2048-bit)
# ============================================================================

def encode_drug_morgan(smiles_list, radius=2, n_bits=2048):
    """
    Convert SMILES to Morgan fingerprints.
    
    Args:
        smiles_list: List of SMILES strings
        radius: Morgan fingerprint radius (typically 2-3)
        n_bits: Fingerprint length (default 2048)
    
    Returns:
        numpy array of shape (n_samples, n_bits)
    
    Required: pip install rdkit
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    
    features = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            features.append(np.array(fp))
        else:
            # Handle invalid SMILES
            features.append(np.zeros(n_bits))
    
    return np.array(features)


# ============================================================================
# Option 2: RDKit Molecular Descriptors
# ============================================================================

def encode_drug_descriptors(smiles_list):
    """
    Extract RDKit molecular descriptors from SMILES.
    
    Args:
        smiles_list: List of SMILES strings
    
    Returns:
        numpy array of shape (n_samples, n_descriptors)
        
    Required: pip install rdkit
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    
    descriptors = []
    descriptor_names = [d[0] for d in Descriptors._descList]
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            d = [Descriptors.CalcMolDescriptors(mol)[desc] for desc in descriptor_names]
            descriptors.append(d)
        else:
            descriptors.append([0] * len(descriptor_names))
    
    return np.array(descriptors)


# ============================================================================
# Option 3: Graph Convolutional Network (GCN) Representation
# ============================================================================

def smiles_to_graph(smiles):
    """
    Convert SMILES to PyTorch Geometric Data object.
    
    Args:
        smiles: SMILES string
    
    Returns:
        torch_geometric.data.Data object or None if invalid SMILES
        
    Required: pip install rdkit torch-geometric torch
    """
    import torch
    from torch_geometric.data import Data
    from rdkit import Chem
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    # Node features (atom properties)
    node_features = []
    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum(),      # Atomic number
            atom.GetDegree(),          # Degree
            atom.GetFormalCharge(),    # Formal charge
            atom.GetIsAromatic(),      # Is aromatic
            atom.GetTotalDegree(),     # Total degree
        ]
        node_features.append(features)
    
    # Edge indices (bonds)
    edge_indices = [[], []]
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_indices[0].extend([i, j])
        edge_indices[1].extend([j, i])  # Undirected
    
    x = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.tensor(edge_indices, dtype=torch.long) if edge_indices[0] else torch.zeros((2, 0), dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index)


def smiles_list_to_graphs(smiles_list):
    """Convert list of SMILES to list of graphs (filter invalid ones)"""
    graphs = [smiles_to_graph(s) for s in smiles_list]
    return [g for g in graphs if g is not None]


# ============================================================================
# Option 4: Pre-trained Molecular Embeddings (ChemBERTa)
# ============================================================================

def encode_drug_chemberta(smiles_list, model_name="DeepChem/ChemBERTa-77M-MTR"):
    """
    Encode SMILES using pre-trained ChemBERTa model.
    
    Args:
        smiles_list: List of SMILES strings
        model_name: Pre-trained model identifier
    
    Returns:
        numpy array of shape (n_samples, embedding_dim)
        
    Required: pip install transformers torch
    """
    import torch
    from transformers import AutoTokenizer, AutoModel
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    embeddings = []
    for smiles in smiles_list:
        inputs = tokenizer(smiles, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
        # Use [CLS] token embedding
        embedding = outputs.last_hidden_state[:, 0, :].numpy()
        embeddings.append(embedding)
    
    return np.vstack(embeddings)


# ============================================================================
# Option 5: Hybrid Drug Encoding
# ============================================================================

def encode_drug_hybrid(smiles_list, use_morgan=True, use_descriptors=True):
    """
    Combine multiple drug encoding strategies.
    
    Args:
        smiles_list: List of SMILES strings
        use_morgan: Include Morgan fingerprints
        use_descriptors: Include molecular descriptors
    
    Returns:
        numpy array of combined features
        
    Required: pip install rdkit scikit-learn
    """
    from sklearn.preprocessing import StandardScaler
    
    features = []
    
    if use_morgan:
        morgan = encode_drug_morgan(smiles_list)
        features.append(morgan)
    
    if use_descriptors:
        descriptors = encode_drug_descriptors(smiles_list)
        # Normalize descriptors
        scaler = StandardScaler()
        descriptors = scaler.fit_transform(descriptors)
        features.append(descriptors)
    
    return np.concatenate(features, axis=1)


# ============================================================================
# Utility Functions
# ============================================================================

def validate_smiles(smiles_list):
    """Check which SMILES are valid"""
    from rdkit import Chem
    
    validity = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        validity.append(mol is not None)
    
    return np.array(validity)


def get_feature_dimension(encoding_method):
    """Get output dimension for different encoding methods"""
    dimensions = {
        "morgan_2048": 2048,
        "morgan_1024": 1024,
        "descriptors": 200,  # Approximate
        "chemberta": 384,
        "chemberta_large": 768,
    }
    return dimensions.get(encoding_method, None)
