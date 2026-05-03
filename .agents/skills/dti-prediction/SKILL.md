---
name: dti-prediction
description: 'Use when writing or running drug-target interaction (DTI) prediction code. Covers drug and protein encoding choices, required Python packages for each encoding family, model architecture selection, training/evaluation workflow, and practical pitfalls. Prefer this skill when the task involves deciding how to encode SMILES or protein sequences, choosing among MLP/CNN/RNN/Transformer/GNN-style models, or assembling an end-to-end DTI pipeline without locking into one fixed implementation.'
argument-hint: 'Task type (e.g., implement-dti-model, choose-encoders, choose-architecture, build-training-pipeline, run-evaluation)'
---

# DTI Prediction

This skill is for **writing and running DTI prediction code**, not for enforcing one exact implementation.

Use it to:
- enumerate valid **drug encodings** and **protein encodings**
- note the **required imports / packages** for each encoding family
- choose a model architecture that matches the chosen representations
- assemble preprocessing, training, validation, and evaluation code
- avoid common mistakes around shapes, scaling, imbalance, and dataset splits

## Default Mindset

This skill should bias toward **good experimental hygiene and reasonably strong baselines**, not the smallest possible code snippet.

Unless the user explicitly asks for a smoke test or toy baseline:
- do not keep `pandas.DataFrame` objects inside the training loop
- do not randomly re-split data when trusted fold files already exist
- do not default to a tiny MLP if a sequence-aware model is feasible
- do not default to very small epoch counts such as `5-15` for the main experiment

Use small models / short runs only for:
- smoke tests
- debugging data flow
- CPU-only emergency baselines

Do **not** assume one default stack is always best. Let the task decide:
- limited compute or quick baseline -> simpler fixed-size features
- best accuracy or transfer learning -> pretrained encoders / richer models
- interpretability -> descriptors, PSSM, attention, simpler heads
- variable-length sequence modeling -> CNN/RNN/Transformer or pooled embeddings

## Workflow

1. Inspect the task constraints: dataset size, available GPU/CPU, latency needs, interpretability needs, and whether the user wants a baseline or a stronger model.
2. Inspect the dataset split semantics before touching the trainer.
   - if a dataset already ships `train/val/test` or fold directories, respect them
   - for current DrugBank fold files, treat each `full_data_fold_i/` directory as one complete split
3. Choose a **drug encoder** and **protein encoder** from the options below.
4. Confirm the needed packages before writing code.
5. Decide the training input pipeline:
   - DataFrame only for loading / validation / filtering
   - encode once to `numpy.ndarray` or `torch.Tensor`
   - feed tensors through `TensorDataset` / `DataLoader`
   - cache expensive encoded features when experiments are repeated
6. Choose a model that matches the feature shapes:
   - fixed-size vectors -> MLP
   - sequence tensors -> CNN / RNN / Transformer
   - molecular graphs -> GNN / graph-drug hybrid model
7. Reuse the nearest implementation from `scripts/`, then adapt it instead of rewriting from scratch.
8. Read only the needed reference file(s) for extra detail.

## Robust Evaluation Guardrails

For any training loop generated with this skill:

1. Save at least one fallback checkpoint even if the monitored metric is undefined.
2. Handle single-class validation explicitly (AUC can be undefined).
3. Validate critical argument bounds before training:
   - `0 < val_ratio < 1`
   - `decision_threshold == -1 or 0 <= decision_threshold <= 1`
   - `early_stop >= 1`
4. Keep cross-fold summary JSON schema stable (avoid conditional key formats).
5. Keep model-selection objective and decision-threshold objective aligned.

See [references/evaluation_guardrails.md](./references/evaluation_guardrails.md).

## Encoding Menu

### Drug encoding options

| Option | Typical output | Required packages | Best fit |
|---|---|---|---|
| Morgan fingerprints | `(n_samples, n_bits)` | `rdkit`, `numpy` | strong baseline, fast experiments |
| RDKit descriptors | `(n_samples, 100-200+)` | `rdkit`, `numpy`, sometimes `pandas` | interpretable chemistry features |
| Molecular graphs / GCN input | list of graphs or batched graph tensors | `rdkit`, `torch`, `torch_geometric` | graph-based drug encoder |
| ChemBERTa / MolBERT embeddings | `(n_samples, hidden_dim)` | `transformers`, `torch`, `numpy` | transfer learning / richer drug features |
| Hybrid drug features | concatenated vectors | depends on components | stronger representation at higher complexity |

### Protein encoding options

| Option | Typical output | Required packages | Best fit |
|---|---|---|---|
| One-hot / numeric sequence encoding | `(n_samples, max_len, channels)` or integer tokens | `numpy` | simple baselines, CNN/RNN input |
| PSSM | `(n_samples, seq_len, 20)` or padded tensor | `numpy`, external PSI-BLAST/HMMER tooling if generating | evolutionary features |
| ESM-2 pooled embeddings | `(n_samples, hidden_dim)` | `torch`, `fair-esm`, `numpy` | strong fixed-size protein features |
| ESM-2 full sequence embeddings | variable length or padded `(n_samples, seq_len, hidden_dim)` | `torch`, `fair-esm`, `numpy` | sequence models over protein embeddings |
| ProtBERT | pooled or sequence embeddings | `transformers`, `torch`, `numpy` | alternative pretrained protein LM |
| Structure-based features | custom structural tensors/vectors | often `Bio.PDB`, `numpy`, domain-specific libs | when PDB/AlphaFold structure matters |
| Hybrid protein features | concatenated or fused representations | depends on components | richer signals if compute allows |

## Package Checklist

Mention package requirements explicitly when generating code.

| Family | Typical imports / packages |
|---|---|
| Morgan / descriptors | `from rdkit import Chem`, `from rdkit.Chem import AllChem, Descriptors` |
| Dense tensor models | `torch`, `torch.nn`, `numpy`, `sklearn` |
| Molecular graphs | `torch_geometric.data`, `torch_geometric.nn` |
| ChemBERTa / ProtBERT | `from transformers import AutoTokenizer, AutoModel` |
| ESM-2 | `import esm`, `torch` |
| PSSM generation | external tools such as PSI-BLAST / HMMER, plus `numpy` for loading results |
| Structure features | `Bio.PDB` or other structure-processing tools when needed |

If the task is only to **write code templates**, package installation can be noted but not executed.

## Architecture Selection

Pick architecture based on representation shape, not fashion.

| Inputs | Recommended model families |
|---|---|
| drug vector + protein vector | MLP |
| drug vector + protein sequence tensor | CNN, RNN, Transformer, vector-sequence fusion |
| drug graph + protein vector | GNN for drug branch + MLP head |
| drug graph + protein sequence | graph-sequence hybrid, GNN + CNN/RNN/Transformer |
| pretrained pooled embeddings on both sides | MLP or shallow fusion network |

Heuristics:
- Start simple if the task is exploratory or dataset quality is uncertain.
- Use pooled pretrained embeddings when you want stronger features without building a full sequence model.
- Use full sequence models only when sequence order is likely important and compute is available.
- Use graph models only if the extra complexity is justified and graph batching is acceptable.
- For DrugBank-like DTI classification, treat `MLP` as a smoke / weak baseline unless both drug and protein are already high-quality pooled embeddings.
- If raw protein sequences are available and compute is acceptable, prefer `CNN` / `RNN` / `Transformer` over mean-pooled one-hot + MLP.

## DrugBank Defaults

When the user asks for DrugBank training and does not force a specific architecture:

### Smoke Test Only
- Drug: Morgan fingerprint
- Protein: one-hot or simple pooled composition
- Model: `SimpleDTI_MLP`
- Epochs: `3-10`
- Purpose: pipeline verification, not final benchmark

### Default Strong Baseline
- Drug: Morgan fingerprint or Morgan + descriptors
- Protein: one-hot / numeric sequence tensor with truncation + padding
- Model: `SimpleDTI_CNN` or `SimpleDTI_RNN`
- Epochs: `30-80`
- Early stopping patience: `8-15`
- Batch size: `32-128` for sequence models depending on memory
- Purpose: first real benchmark worth reporting

### Stronger GPU Path
- Drug: richer features or graph encoder
- Protein: ESM2 pooled/full embeddings
- Model: `SimpleDTI_Transformer` or graph-sequence hybrid
- Epochs: `20-60`
- Purpose: stronger accuracy once the baseline is stable

If the user says only "write DTI code on DrugBank", prefer the **Default Strong Baseline**, not the smoke-test MLP.

## Reusable Files

Use the nearest file instead of rewriting from zero:

| Need | File |
|---|---|
| drug encoders | [scripts/drug_encoders.py](./scripts/drug_encoders.py) |
| protein encoders | [scripts/protein_encoders.py](./scripts/protein_encoders.py) |
| model classes | [scripts/model_architectures.py](./scripts/model_architectures.py) |
| split-aware tensor loaders / trainer / fold evaluation | [scripts/training_template.py](./scripts/training_template.py) |

Read the following references only when needed:

| Need | File |
|---|---|
| detailed encoding tradeoffs | [references/encoding_options_detail.md](./references/encoding_options_detail.md) |
| architecture comparison | [references/model_architectures_detail.md](./references/model_architectures_detail.md) |
| training pitfalls | [references/critical_considerations.md](./references/critical_considerations.md) |
| robust evaluation defaults | [references/evaluation_guardrails.md](./references/evaluation_guardrails.md) |
| debugging | [references/troubleshooting.md](./references/troubleshooting.md) |
| example combinations | [references/recommended_combinations.md](./references/recommended_combinations.md) |

## Data Loading Integration

When loading DrugBank folds from the companion `dataloader-datasets` skill, use its real helper shape:

```python
from load_single_fold import load_fold

train_df = load_fold(fold=0, split="train")
val_df = load_fold(fold=0, split="val")
test_df = load_fold(fold=0, split="test")

X_train = train_df[["SMILES", "Target Sequence"]]
y_train = train_df["Label"].to_numpy()
```

Do not assume a `from datasets import load_fold` API unless such a package actually exists in the project.

For the current DrugBank files:
- do not concatenate `train.csv` from other folds
- use `train.csv` of the current fold as the training pool
- if `val.csv` duplicates `test.csv`, create an internal validation split from that fold's `train.csv`
- once encoded, move to tensors and `DataLoader`; do not continue to train from DataFrames

## What To Pay Attention To

- Match encoder output shapes to the model input contract.
- Normalize continuous features such as descriptors before training.
- Do not randomly mix train/val/test after dataset folds are provided.
- Handle invalid SMILES and non-standard amino acids explicitly.
- Be careful with long protein sequences: truncation, padding, pooling, and memory all matter.
- For imbalanced labels, consider `pos_weight`, PR metrics, and stratified splitting.
- Pretrained encoders often require model downloads and GPU memory; say so in generated code or comments.
- Graph pipelines usually need custom batching and may not fit the plain tensor trainer without adaptation.
- Prefer reusing existing encoder/model/trainer code and adapting only the missing parts.
- Treat DataFrames as an ingestion layer, not a training representation.
- Encode once per split, not once per epoch.
- Keep a clear distinction between smoke-test defaults and benchmark defaults.

## Default Behavior For This Skill

When asked to implement DTI code:

1. inspect whether the dataset already provides trusted train/val/test folds
2. choose a reasonable encoder pair from the menu above
3. move from DataFrame -> encoded arrays/tensors -> `DataLoader`
4. choose an architecture that matches the tensor/graph shapes
5. default to a sequence-aware baseline for DrugBank unless the user explicitly asks for a tiny baseline
6. use epoch ranges that are appropriate for a real experiment (`30-80` with early stopping for classic DrugBank baselines)
7. reuse the nearest script in `scripts/`
8. pull extra detail from exactly one or two reference files if needed

Keep freedom high unless the user asks for a specific architecture or encoding.
