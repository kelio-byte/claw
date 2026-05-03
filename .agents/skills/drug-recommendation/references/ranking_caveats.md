# Ranking Caveats

## 1. Score Meaning Comes First

Before showing a top-k list, say what the score means.

- binary DTI model -> `predicted_interaction_probability`
- affinity regression model -> `predicted_affinity`
- fused score -> `final_rank_score`

If the score type is ambiguous, the ranking is easy to misread.

## 2. Candidate Pool Defines The Task

Always state where the candidates came from:

- unique drugs from one DrugBank fold
- an FDA-approved subset
- a custom CSV library
- a DRKG neighborhood expansion

The same drug ranked #3 in a 100-drug pool and #3 in a 10,000-drug pool are not comparable outcomes.

## 3. Binary DTI Is Not The Same As DTA

Current DrugBank folds in this repo use binary labels.

That means:
- the output is appropriate for prioritization
- the output is not a physical binding constant
- it is safer to describe the list as a shortlist of likely interactors

If the user truly wants affinity ranking, switch to a regression dataset and label space.

## 4. Top-k Output Schema

Good default columns:

- `rank`
- `model_score`
- `score_type`
- `SMILES`
- `drug_id` if available
- `drug_name` if available
- `target_id` or `target_name` if available
- `target_length`
- `kg_score` if KG reranking is used
- `evidence_score` if web or literature scoring is used
- `final_score` if multiple layers are fused

## 5. Deduplication Matters

If the candidate source contains repeated or near-duplicated compounds:

- deduplicate exact `SMILES` before ranking when appropriate
- say whether salt forms or stereoisomers were kept separate
- do not let duplicates inflate apparent top-k diversity

## 6. Novelty Claims Need Care

A high rank does not mean a candidate is novel.

Check whether:
- the drug-target pair appeared in training
- the drug scaffold is extremely close to known positives
- the KG already contains a direct relation that trivializes the result

## 7. Evaluation Suggestions

For internal benchmarking, consider:

- AUROC and AUPRC for the base classifier
- recall at `k`
- hit rate at `k`
- enrichment over a random baseline
- Spearman or Pearson for affinity regression

For prospective recommendation, focus on:

- candidate plausibility
- evidence diversity
- ability to explain why each candidate surfaced

## 8. Explain The Final Score

If using multiple components:

```text
final_score = w_model * model_score + w_kg * kg_score + w_evidence * evidence_score
```

Report:
- the exact formula
- the normalization strategy
- the weights
- whether each extra term changed the top-k ordering

## 9. Safety Boundary

Drug recommendation in this project should be framed as:
- computational prioritization
- hypothesis generation
- repurposing exploration

It should not be framed as:
- patient-specific treatment advice
- dosing advice
- prescription recommendation
