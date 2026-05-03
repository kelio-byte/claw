flow# Evidence Enrichment

## Overview

This file covers the optional second layer that sits on top of a model-based ranking:

- DRKG support
- online evidence
- literature and approval annotations

Use these layers to explain, filter, or rerank candidates.
Do not hide them inside the base model score.

## A. KG Evidence

### Good uses

- show that a candidate has pathway, disease, or gene-neighborhood support
- surface indirect biological context around the target
- prioritize candidates with richer mechanistic support

### Recommended data flow

1. map the compound and target to DRKG IDs
2. inspect coverage with `drkg-knowledge-graph`
3. build pair features or support statistics
4. join the KG result back to the ranked candidate table

### Preferred scoring style

Keep a separate column such as:
- `kg_pair_known`
- `kg_relation_count`
- `kg_support_score`

Only compute a fused `final_score` if the user actually wants reranking.

## B. Online Evidence

### When to use it

- the user asks for current status
- approval, indication, or trial information matters
- the top-k list should include citations
- the candidate list needs a quick plausibility screen

### Typical information to fetch

- approval or withdrawal status
- mechanism of action
- target mentions in product labels or databases
- recent publications or reviews
- clinical trial activity

### Important operating rule

If current facts matter, browse the web and cite sources.
Do not rely on stale memory for approval, safety, regulation, or active trial status.

### How to use the evidence

Prefer one of these patterns:

1. **Annotation only**
   - keep the ranking unchanged
   - add evidence columns and notes

2. **Filtering**
   - remove candidates that violate a stated constraint such as non-approved status
   - explain the filter explicitly

3. **Soft reranking**
   - convert evidence to a small normalized score
   - keep its weight smaller than the base model unless the task is evidence-first

## C. Suggested Output Columns

For enriched outputs, consider:

- `model_score`
- `kg_support_score`
- `evidence_score`
- `final_score`
- `mechanism_note`
- `approval_status`
- `evidence_source_summary`

## D. Good Final Narration

A strong final explanation usually says:

- what model created the base ranking
- whether KG changed the ordering
- whether web evidence only annotated or also reranked
- which candidates remained high across all layers
