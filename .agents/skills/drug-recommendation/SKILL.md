---
name: drug-recommendation
description: 'Use when the task is to recommend, rank, reprioritize, or shortlist candidate drugs for a target, disease, or mechanism by combining DTI/DTA model scores, DRKG context, and optional online evidence into a top-k output. Covers candidate-set design, saved-model inference, top-k reporting, score fusion, and non-clinical caveats.'
argument-hint: 'Task type (e.g., rank-for-target, train-and-rank, kg-rerank, evidence-enrich, repurposing-shortlist)'
---

# Drug Recommendation

This skill is for the final task of **candidate drug prioritization**.

Use it to:
- turn a target sequence, target gene, or target mechanism into a ranked candidate drug list
- train a DTI or DTA model, save its artifacts, and reuse them for inference
- rank candidate drugs and return a top-k table
- combine molecular model scores with DRKG-derived context
- attach current evidence from online sources when the user wants up-to-date support

This skill is for **research prioritization and hypothesis generation**, not clinical prescribing.
Do not present the output as medical advice or proof of efficacy.

## When to Use

- recommend drugs for a target protein or gene
- rank a candidate library against one target
- do drug repurposing or shortlist generation
- return top-k binders or top-k likely interactors
- compare multiple scoring routes before selecting candidates
- enrich a model-based ranking with KG or current literature support

## Core Distinctions

- **Binary DTI data** produces an interaction-likelihood ranking, not a true affinity ranking.
- **Continuous DTA data** can produce an affinity ranking when labels are real values such as `Kd`, `Ki`, `IC50`, `EC50`, `pKd`, or `pKi`.
- **Candidate pool choice defines the task**. Ranking among FDA-approved drugs is not the same problem as ranking among all molecules in a benchmark.
- **Evidence layers should be explicit**. Do not silently mix model score, KG score, and web evidence without stating how the final score was formed.

## Workflow

1. Define the recommendation target.
   - one protein sequence
   - one gene / receptor / kinase / enzyme
   - one disease mechanism that may require a target expansion step
2. Define the candidate pool.
   - all unique drugs in a benchmark fold
   - a custom CSV with `SMILES`
   - an approved-drug subset
   - a KG-expanded neighborhood shortlist
3. Choose the scoring route.
   - quick baseline: binary DTI model score
   - stronger affinity route: DTA regression
   - knowledge-aware route: KG fusion or KG reranking
   - evidence-aware route: online annotation or evidence-based reranking
4. Train or load a model.
5. Score all candidates against the target.
6. Sort descending and return a top-k table with score meaning and caveats.

## Recommended Decision Table

| Situation | Best first route |
|---|---|
| Current repo only has DrugBank binary labels and you need a usable shortlist fast | binary DTI ranking |
| You have Davis / KIBA / custom affinity values | DTA regression ranking |
| You already mapped compounds and targets to DRKG IDs | KG-enhanced reranking or fusion |
| The user cares about current approval status, mechanism, or publications | model ranking plus online evidence enrichment |
| The user wants explainable ranking | simple DTI baseline plus explicit evidence columns |

## Reusable Files

### New files in this skill

| Need | File |
|---|---|
| train a baseline saved-model recommender | [scripts/train_mlp_recommender.py](./scripts/train_mlp_recommender.py) |
| rank candidate drugs for one target with a saved model | [scripts/rank_target_drugs.py](./scripts/rank_target_drugs.py) |
| shared helpers for the training and ranking scripts | [scripts/recommendation_common.py](./scripts/recommendation_common.py) |

### Reuse from the other skills

| Need | File |
|---|---|
| load DrugBank folds | [../dataloader-datasets/scripts/load_single_fold.py](../dataloader-datasets/scripts/load_single_fold.py) |
| stronger data-loading patterns | [../dataloader-datasets/scripts/load_cv_folds.py](../dataloader-datasets/scripts/load_cv_folds.py) |
| drug encoders | [../dti-prediction/scripts/drug_encoders.py](../dti-prediction/scripts/drug_encoders.py) |
| protein encoders | [../dti-prediction/scripts/protein_encoders.py](../dti-prediction/scripts/protein_encoders.py) |
| model architectures | [../dti-prediction/scripts/model_architectures.py](../dti-prediction/scripts/model_architectures.py) |
| DRKG pair features | [../drkg-knowledge-graph/scripts/build_kg_features.py](../drkg-knowledge-graph/scripts/build_kg_features.py) |
| DRKG lookup / inspection | [../drkg-knowledge-graph/scripts/query_drkg.py](../drkg-knowledge-graph/scripts/query_drkg.py) |

## References To Read On Demand

Read only the reference file that matches the current route:

| Need | File |
|---|---|
| end-to-end recommendation routes and commands | [references/recommendation_workflows.md](./references/recommendation_workflows.md) |
| score meaning, top-k output design, and evaluation caveats | [references/ranking_caveats.md](./references/ranking_caveats.md) |
| KG reranking and online evidence enrichment | [references/evidence_enrichment.md](./references/evidence_enrichment.md) |

## Practical Defaults

When the user asks for “药物推荐” without extra constraints:

1. Treat it as **candidate ranking**, not a claim of therapeutic recommendation.
2. If the current dataset is DrugBank binary classification:
   - train a DTI classifier
   - save the model
   - rank a defined candidate pool for the target
   - report the score as `predicted_interaction_probability`
3. If the user also wants richer evidence:
   - annotate top-k with KG support
   - if current facts matter, add online evidence with citations
4. Keep the output explicit:
   - target identifier
   - candidate identifier
   - score
   - score type
   - rank
   - evidence columns if used

## Important Warnings

- Do not call a binary DrugBank model output “affinity” unless you retrained on continuous affinity labels.
- Do not compare rankings from different candidate pools as if they were directly interchangeable.
- If using DRKG direct compound-gene edges on a DrugBank-derived benchmark, review leakage risk first.
- If current approval, safety, or trial status matters, verify it online instead of relying on static memory.
- Always separate **model score** from **evidence annotation** in the final output table.

## Default Behavior For This Skill

When asked to build a recommendation workflow:

1. define the target and candidate pool
2. determine whether the score should be DTI probability or DTA affinity
3. reuse the nearest loader, encoder, and architecture from the existing skills
4. save model weights and metadata if training is part of the task
5. rank candidates and return a top-k table with score interpretation
6. only add KG or online evidence as an explicit second layer
