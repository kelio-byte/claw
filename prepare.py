import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = "facebook/esm2_t33_650M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)
model.eval()

data_dir = "datasets/drugbank"

# 1️⃣ 收集所有序列
all_seqs = set()

for file in os.listdir(data_dir):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join(data_dir, file))
        all_seqs.update(df["Target Sequence"].tolist())

all_seqs = list(all_seqs)
print(f"Total unique sequences: {len(all_seqs)}")

# 2️⃣ 批量计算 embedding
def compute_embeddings(seqs, batch_size=8):
    embeddings = {}

    for i in tqdm(range(0, len(seqs), batch_size)):
        batch_seqs = seqs[i:i+batch_size]

        tokens = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True)
        tokens = {k: v.to(device) for k, v in tokens.items()}

        with torch.no_grad():
            outputs = model(**tokens)

        # mean pooling
        emb = outputs.last_hidden_state.mean(dim=1)

        for seq, e in zip(batch_seqs, emb):
            embeddings[seq] = e.cpu()

    return embeddings

emb_dict = compute_embeddings(all_seqs)

# 3️⃣ 保存
torch.save(emb_dict, "protein_embeddings.pt")
print("Saved to protein_embeddings.pt")