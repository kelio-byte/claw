import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, accuracy_score, f1_score
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm
import esm
import os
import warnings
warnings.filterwarnings('ignore')

class DTIDataset(Dataset):
    def __init__(self, csv_path, max_seq_len=1024):
        self.df = pd.read_csv(csv_path)
        self.max_seq_len = max_seq_len
        
        # Load ESM-2 model for protein encoding
        self.esm_model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.esm_model.eval()
        self.batch_converter = self.alphabet.get_batch_converter()

    def smiles_to_morgan(self, smiles, radius=2, n_bits=2048):
        """Convert SMILES to Morgan fingerprint"""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros((n_bits,))
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp)

    def encode_protein_sequence(self, sequence):
        """Encode protein sequence using ESM-2"""
        # Prepare data for ESM model
        data = [("protein", sequence)]
        
        try:
            batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
            
            # Truncate if sequence is too long
            if batch_tokens.size(1) > self.max_seq_len + 2:  # +2 for BOS/EOS tokens
                batch_tokens = batch_tokens[:, :self.max_seq_len + 2]
            
            with torch.no_grad():
                results = self.esm_model(batch_tokens, repr_layers=[33], return_contacts=False)
                token_representations = results["representations"][33]
                
                # Extract representations for the original sequence (exclude BOS/EOS)
                sequence_rep = token_representations[0, 1:-1, :].mean(dim=0)  # Average pooling
                
            return sequence_rep.numpy()
        except Exception as e:
            print(f"Error processing sequence: {e}")
            return np.zeros(1280)  # Return zeros for invalid sequences

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smiles = row['SMILES']
        target_seq = row['Target Sequence']
        label = row['Label']

        # Convert SMILES to Morgan fingerprint
        drug_features = self.smiles_to_morgan(smiles)
        
        # Encode protein sequence using ESM-2
        protein_features = self.encode_protein_sequence(target_seq)

        return {
            'drug_features': torch.tensor(drug_features, dtype=torch.float),
            'protein_features': torch.tensor(protein_features, dtype=torch.float),
            'label': torch.tensor(label, dtype=torch.long)
        }

class DTIPredictor(nn.Module):
    def __init__(self, drug_input_dim=2048, protein_input_dim=1280, hidden_dim=512, dropout_rate=0.3):
        super(DTIPredictor, self).__init__()
        
        # Drug feature processing
        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Protein feature processing
        self.protein_encoder = nn.Sequential(
            nn.Linear(protein_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Combined features processing
        combined_dim = hidden_dim  # After concatenating both encoders
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )

    def forward(self, drug_features, protein_features):
        drug_encoded = self.drug_encoder(drug_features)
        protein_encoded = self.protein_encoder(protein_features)
        
        # Concatenate encoded features
        combined_features = torch.cat([drug_encoded, protein_encoded], dim=1)
        
        # Predict interaction probability
        output = self.classifier(combined_features)
        return output.squeeze()

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(dataloader, desc="Training"):
        drug_features = batch['drug_features'].to(device)
        protein_features = batch['protein_features'].to(device)
        labels = batch['label'].float().to(device)
        
        optimizer.zero_grad()
        
        outputs = model(drug_features, protein_features)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Collect predictions and labels for metrics
        all_preds.extend(outputs.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    binary_preds = (all_preds > 0.5).astype(int)
    
    auc_score = roc_auc_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0
    acc = accuracy_score(all_labels, binary_preds)
    f1 = f1_score(all_labels, binary_preds) if len(np.unique(binary_preds)) > 1 else 0
    
    return avg_loss, auc_score, acc, f1

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            drug_features = batch['drug_features'].to(device)
            protein_features = batch['protein_features'].to(device)
            labels = batch['label'].float().to(device)
            
            outputs = model(drug_features, protein_features)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            # Collect predictions and labels for metrics
            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    binary_preds = (all_preds > 0.5).astype(int)
    
    auc_score = roc_auc_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0
    acc = accuracy_score(all_labels, binary_preds)
    f1 = f1_score(all_labels, binary_preds) if len(np.unique(binary_preds)) > 1 else 0
    
    return avg_loss, auc_score, acc, f1

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model parameters
    drug_input_dim = 2048  # Morgan fingerprint size
    protein_input_dim = 1280  # ESM-2 embedding size
    hidden_dim = 512
    dropout_rate = 0.3
    learning_rate = 1e-4
    epochs = 50
    batch_size = 16
    max_seq_len = 1024  # Maximum protein sequence length
    
    # Initialize model
    model = DTIPredictor(
        drug_input_dim=drug_input_dim,
        protein_input_dim=protein_input_dim,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate
    ).to(device)
    
    # Loss function and optimizer
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training fold indices
    train_folds = [0, 1, 2, 3, 4]
    test_folds = [0, 1, 2, 3, 4]
    
    # Perform cross-validation
    fold_results = []
    
    for fold_idx in range(5):
        print(f"\n{'='*50}")
        print(f"Starting Fold {fold_idx}")
        print(f"{'='*50}")
        
        # Define training and validation sets for this fold
        val_fold = fold_idx
        train_folds_current = [i for i in range(5) if i != val_fold]
        
        # Load training data
        train_datasets = []
        for train_fold in train_folds_current:
            train_path = f'datasets/drugbank/train_data{train_fold}.csv'
            if os.path.exists(train_path):
                train_dataset = DTIDataset(train_path, max_seq_len=max_seq_len)
                train_datasets.append(train_dataset)
        
        # Combine training datasets
        from torch.utils.data import ConcatDataset
        train_dataset_combined = ConcatDataset(train_datasets)
        train_loader = DataLoader(train_dataset_combined, batch_size=batch_size, shuffle=True)
        
        # Load validation data
        val_path = f'datasets/drugbank/test_data_{val_fold}.csv'
        val_dataset = DTIDataset(val_path, max_seq_len=max_seq_len)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"Training samples: {len(train_dataset_combined)}")
        print(f"Validation samples: {len(val_dataset)}")
        
        # Training loop for this fold
        best_val_auc = 0
        patience_counter = 0
        patience = 5
        
        fold_train_losses = []
        fold_val_losses = []
        fold_val_aucs = []
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Training
            train_loss, train_auc, train_acc, train_f1 = train_epoch(
                model, train_loader, optimizer, criterion, device
            )
            
            # Validation
            val_loss, val_auc, val_acc, val_f1 = validate_epoch(
                model, val_loader, criterion, device
            )
            
            fold_train_losses.append(train_loss)
            fold_val_losses.append(val_loss)
            fold_val_aucs.append(val_auc)
            
            print(f"Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}, "
                  f"Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}, "
                  f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Early stopping based on validation AUC
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                # Save best model for this fold
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_auc': val_auc,
                    'epoch': epoch
                }, f'best_model_fold_{fold_idx}.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Store results for this fold
        fold_results.append({
            'fold': fold_idx,
            'final_train_loss': fold_train_losses[-1],
            'final_val_loss': fold_val_losses[-1],
            'best_val_auc': best_val_auc,
            'final_val_auc': fold_val_aucs[-1],
            'final_val_acc': val_acc,
            'final_val_f1': val_f1
        })
        
        print(f"Fold {fold_idx} completed. Best validation AUC: {best_val_auc:.4f}")
    
    # Print final cross-validation results
    print("\n" + "="*60)
    print("Cross-Validation Results Summary:")
    print("="*60)
    
    for result in fold_results:
        print(f"Fold {result['fold']}: AUC={result['best_val_auc']:.4f}, "
              f"Acc={result['final_val_acc']:.4f}, F1={result['final_val_f1']:.4f}")
    
    # Calculate mean and std across folds
    mean_auc = np.mean([r['best_val_auc'] for r in fold_results])
    std_auc = np.std([r['best_val_auc'] for r in fold_results])
    mean_acc = np.mean([r['final_val_acc'] for r in fold_results])
    std_acc = np.std([r['final_val_acc'] for r in fold_results])
    mean_f1 = np.mean([r['final_val_f1'] for r in fold_results])
    std_f1 = np.std([r['final_val_f1'] for r in fold_results])
    
    print(f"\nMean AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"Mean F1 Score: {mean_f1:.4f} ± {std_f1:.4f}")

if __name__ == "__main__":
    main()