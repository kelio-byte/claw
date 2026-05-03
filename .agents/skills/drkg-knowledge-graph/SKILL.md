---
name: drkg-knowledge-graph
description: 'Use when working with the local DRKG biomedical knowledge graph in `drkg/`. Covers entity and relation lookup, TransE embedding loading, relation subset selection, entity alignment requirements, and building KG-enhanced features for DTI tasks once compound and gene IDs are mapped.'
argument-hint: 'Task type (e.g., inspect-drkg, find-entity, align-ids, build-kg-features, kg-enhanced-dti)'
---

# DRKG Knowledge Graph

This skill is for using the local DRKG resource already bundled in the project.

Use it to:
- inspect DRKG entities, relations, and neighbors
- load entity and relation embeddings from local `.npy` files
- decide which relation subsets are appropriate for a DTI task
- build KG-derived pair features once dataset rows are aligned to DRKG IDs
- design KG-enhanced DTI pipelines that cooperate with the dataset and DTI skills

Do not assume alignment already exists. The current DrugBank fold CSVs contain `SMILES`, `Target Sequence`, and `Label`, but not DRKG-ready IDs.

## Local Resource Inventory

The current repository already contains:

- `drkg/drkg.tsv`: 5,874,261 triples
- `drkg/embed/entities.tsv`: 97,238 entities
- `drkg/embed/relations.tsv`: 107 relations
- `drkg/embed/DRKG_TransE_l2_entity.npy`: entity embeddings, shape `(97238, 400)`
- `drkg/embed/DRKG_TransE_l2_relation.npy`: relation embeddings, shape `(107, 400)`
- `drkg/entity2src.tsv`: provenance hints per entity
- `drkg/relation_glossary.tsv`: relation descriptions and source glossary

The graph contains many `Compound::DBxxxx` DrugBank compounds and `Gene::<entrez_id>` gene entities, which are promising for DTI augmentation.

## When to Use

- inspect DRKG coverage for compounds, genes, diseases, GO terms, or pathways
- query entity neighborhoods before designing a KG-enhanced model
- load DRKG embeddings for compounds or genes already mapped to DRKG IDs
- build pairwise KG features from mapped `Compound::...` and `Gene::...` columns
- choose relation subsets for explanation, retrieval, or DTI augmentation
- plan a safe evaluation that avoids direct label leakage from graph edges

## Workflow

1. Confirm whether the task is graph inspection, entity alignment, feature extraction, or KG-enhanced DTI modeling.
2. If the dataset does not already contain mapped IDs such as `kg_compound_id` and `kg_gene_id`, read [references/mapping_alignment.md](./references/mapping_alignment.md) first.
3. Validate mapping quality before feature extraction:
   - no conflicting key->entity mappings
   - measurable DRKG coverage
   - expected entity prefixes (`Compound::`, `Gene::`)
   Use [scripts/validate_alignment_mapping.py](./scripts/validate_alignment_mapping.py).
4. For graph inspection or debugging, start with:
   - [scripts/load_drkg.py](./scripts/load_drkg.py)
   - [scripts/query_drkg.py](./scripts/query_drkg.py)
5. For pairwise feature extraction on mapped rows, use [scripts/build_kg_features.py](./scripts/build_kg_features.py).
6. For model-level integration choices, read:
   - [references/integration_patterns.md](./references/integration_patterns.md)
   - [references/relation_selection_and_leakage.md](./references/relation_selection_and_leakage.md)
   - [references/mapping_quality_guardrails.md](./references/mapping_quality_guardrails.md)

## Reusable Files

| Need | File |
|---|---|
| load vocabularies, embeddings, neighbors | [scripts/load_drkg.py](./scripts/load_drkg.py) |
| inspect entities from the command line | [scripts/query_drkg.py](./scripts/query_drkg.py) |
| build KG feature matrices for mapped rows | [scripts/build_kg_features.py](./scripts/build_kg_features.py) |
| validate mapping conflicts and coverage | [scripts/validate_alignment_mapping.py](./scripts/validate_alignment_mapping.py) |
| understand mapping requirements | [references/mapping_alignment.md](./references/mapping_alignment.md) |
| mapping quality checklist | [references/mapping_quality_guardrails.md](./references/mapping_quality_guardrails.md) |
| choose integration strategy | [references/integration_patterns.md](./references/integration_patterns.md) |
| choose relations and avoid leakage | [references/relation_selection_and_leakage.md](./references/relation_selection_and_leakage.md) |

## How This Skill Fits the Other Two

Recommended three-skill workflow:

1. `dataloader-datasets`
   - load DrugBank fold data
   - inspect columns and splits
2. `drkg-knowledge-graph`
   - align compounds and targets to DRKG IDs
   - query graph context
   - extract KG features or embeddings
3. `dti-prediction`
   - encode SMILES and protein sequences
   - fuse KG features with molecular and sequence features
   - train and evaluate the final DTI model

## Practical Default

When the user asks for a high-performance but realistic KG-enhanced DTI pipeline:

1. load DrugBank folds with the dataset skill
2. confirm whether mapped compound and gene IDs exist
3. if IDs exist, start with a late-fusion baseline:
   - drug encoder from `dti-prediction`
   - protein encoder from `dti-prediction`
   - DRKG pair features from `build_kg_features.py`
4. only move to larger subgraph or relation-aware architectures after the baseline works

## Critical Warning: Leakage

DRKG includes direct compound-gene relations such as `DRUGBANK::target::Compound:Gene`.

If the benchmark labels are also derived from DrugBank or overlapping curation sources, using those direct edges as input features can leak the answer.

Therefore:
- for exploratory or retrieval tasks, direct relations may be acceptable
- for fair DTI benchmarking, review [references/relation_selection_and_leakage.md](./references/relation_selection_and_leakage.md) before feature design
- do not claim a fair predictive gain unless you have explicitly checked for relation leakage

## Default Behavior For This Skill

When asked to use DRKG:

1. verify the local DRKG files exist
2. determine whether row-level entity alignment already exists
3. inspect only the relevant graph slice and relation families
4. prefer embedding fusion or carefully filtered relation features before more complex graph models
5. surface leakage risk whenever direct compound-gene edges overlap the evaluation target
