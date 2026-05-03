# Recommendation Workflows

## Overview

This file expands the main routes for turning existing project assets into a drug recommendation pipeline.

Choose one route first, then add extra layers only if they materially help.

## Workflow A: Binary DTI Ranking With Current DrugBank Data

Use this when:
- the repo only has binary interaction labels
- you want a fast baseline that can already rank a candidate pool
- “affinity” can be interpreted as a proxy score, not a true physical affinity

### What this route means

The trained model predicts the likelihood that a drug-target pair belongs to the positive class.
The ranking output should be labeled as:
- `predicted_interaction_probability`
- `binding_likelihood_score`
- `DTI ranking score`

Do not label it as `predicted_Kd` or `predicted_affinity`.

### Minimal route

1. Train a saved-model baseline:

```bash
python .agents/skills/drug-recommendation/scripts/train_mlp_recommender.py \
  --fold 0 \
  --output-dir artifacts/recommender/fold0
```

2. Rank a candidate CSV for one target:

```bash
python .agents/skills/drug-recommendation/scripts/rank_target_drugs.py \
  --model-dir artifacts/recommender/fold0 \
  --target-sequence "MTEITAAMVKELRESTGAGMMDCKNALSETQHEWAY..." \
  --candidates-csv candidates.csv \
  --output outputs/fold0_target_rank.csv \
  --topk 20
```

3. Or rank the unique drugs already present in one DrugBank fold:

```bash
python .agents/skills/drug-recommendation/scripts/rank_target_drugs.py \
  --model-dir artifacts/recommender/fold0 \
  --target-sequence "MTEITAAMVKELRESTGAGMMDCKNALSETQHEWAY..." \
  --drugbank-fold 0 \
  --output outputs/fold0_drugbank_pool_rank.csv \
  --topk 20
```

### Good default output columns

- `rank`
- `SMILES`
- `model_score`
- `score_type`
- `target_length`
- custom ID / name columns if present

## Workflow B: DTA Regression Ranking

Use this when:
- you have continuous affinity labels such as `Kd`, `Ki`, `IC50`, `EC50`, `pKd`, or `pKi`
- the user explicitly wants affinity ranking
- you need a score that preserves continuous ordering better than binary DTI

### What changes compared with Workflow A

- labels become continuous values
- the loss becomes `MSELoss`, `L1Loss`, or `HuberLoss`
- evaluation should include regression metrics such as:
  - RMSE
  - MAE
  - Pearson
  - Spearman
  - Concordance Index
- the final score name should reflect the label space:
  - `predicted_pKd`
  - `predicted_affinity`
  - `predicted_Kd_nM`

### Recommended implementation approach

1. Use `dataloader-datasets` to load Davis, KIBA, or a custom affinity dataset.
2. Use `dti-prediction` to choose drug and protein encoders.
3. Reuse the training script in this skill as the skeleton, but switch:
   - task type metadata
   - model output interpretation
   - loss function
   - evaluation metrics
4. Keep the ranking script logic unchanged except for the score label and optional ascending/descending logic if needed by the label convention.

## Workflow C: KG-Enhanced Recommendation

Use this when:
- compounds and targets can be mapped to DRKG IDs
- the user wants biology-aware reranking or better explanations
- you want a second evidence layer beyond the molecular model

### Three safe integration patterns

1. **Late fusion**
   - compute a base model score from the DTI or DTA model
   - compute DRKG features or support statistics separately
   - combine them in a transparent final score

2. **Feature fusion**
   - build DRKG pair features with `build_kg_features.py`
   - concatenate them with molecular features
   - retrain the model

3. **Post-hoc evidence reranking**
   - keep the trained DTI model unchanged
   - adjust only the ordering of the already scored candidate list using KG support

### Example safe reranking formula

Normalize every component first, then combine:

```text
final_score = 0.70 * model_score + 0.20 * kg_support_score + 0.10 * evidence_score
```

This is only a template. The actual weights should be justified and reported.

### Leakage warning

If the evaluation labels overlap with direct `Compound-Gene` relations already present in DRKG, direct relation features may leak the answer.
Use filtered relations or clearly state that the KG layer is for retrieval / explanation rather than fair predictive benchmarking.

## Workflow D: Online Evidence Enrichment

Use this when:
- the user wants current evidence
- approval status, indications, publications, or trial activity matter
- the ranking should be annotated with up-to-date support

### Good uses of online enrichment

- verify whether a top-k candidate is approved, investigational, or withdrawn
- annotate mechanism-of-action
- attach literature support or assay evidence
- surface contraindications or obvious translational blockers

### What online evidence should not do

- silently replace the model ranking
- overrule the candidate pool without explanation
- be treated as clinically sufficient evidence

## Recommended End Product

For a polished recommendation response, return:

1. the scoring route used
2. the candidate pool definition
3. the top-k ranked table
4. score interpretation
5. any KG or online evidence columns
6. the main caveats
