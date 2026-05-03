# Integration Patterns

This file describes practical ways to combine DRKG with the other two skills for DTI work.

## Recommended Starting Point: Late Fusion

Once `kg_compound_id` and `kg_gene_id` are available, start with a late-fusion baseline:

1. use `dataloader-datasets` to load DrugBank folds
2. use `dti-prediction` to encode:
   - drugs from SMILES
   - proteins from target sequences
3. use `build_kg_features.py` to create DRKG pair features
4. concatenate or fuse the three branches in a shallow predictor

This is usually the best first step because it is:
- easy to debug
- compatible with current scripts
- strong enough to test whether KG information adds signal

## Minimal Fusion Recipe

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

from build_kg_features import DRKGPairFeatureBuilder
from load_single_fold import load_fold

train_df = load_fold(fold=0, split="train")
val_df = load_fold(fold=0, split="val")

# train_df / val_df must already contain kg_compound_id and kg_gene_id
builder = DRKGPairFeatureBuilder()
kg_train, train_report = builder.transform_dataframe(train_df)
kg_val, val_report = builder.transform_dataframe(val_df)

scaler = StandardScaler()
kg_train = scaler.fit_transform(kg_train)
kg_val = scaler.transform(kg_val)
```

Then fuse `kg_train` with the drug and protein features from the DTI skill.

## Stronger Pattern: Learned Fusion

After the baseline works:

- drug branch: Morgan or graph encoder
- protein branch: pooled ESM-2 or another strong encoder
- KG branch: DRKG pair features or entity embeddings
- fusion head: MLP or Transformer-style fusion block

This often improves performance while keeping the pipeline modular.

## Advanced Pattern: Contextual KG Expansion

Move to subgraph-aware methods only after late fusion is stable.

Possible next steps:
- retrieve compound-centered and gene-centered neighbors
- add disease, pathway, GO, or side-effect context
- aggregate neighbor embeddings
- feed the aggregated KG context into the final model

This is higher effort and easier to get wrong, so do it after the baseline proves useful.

## When To Use KG Embeddings vs Relation Flags

### Use embeddings when:
- you want a compact numeric representation
- alignment coverage is decent
- you want to keep the model simple

### Use direct relation flags when:
- you need interpretability
- you want to know which graph sources explain a pair
- you are carefully controlling leakage

### Use both when:
- you want a strong structured baseline
- you can justify the extra feature dimension

## Important Evaluation Rule

If the benchmark is derived from DrugBank-style drug-target annotations, direct compound-gene edges may leak labels.

Before claiming a predictive improvement:
- inspect relation overlap
- decide whether direct relations should be filtered
- report the choice explicitly
