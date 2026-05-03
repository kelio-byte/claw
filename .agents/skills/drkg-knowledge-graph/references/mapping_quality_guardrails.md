# Mapping Quality Guardrails

Before KG feature extraction, validate mapping quality.

## Required checks

1. No conflicting mappings for the same source key
- bad: one `SMILES` maps to multiple `kg_compound_id`
- bad: one target sequence maps to multiple `kg_gene_id`

2. Coverage in DRKG is measurable and acceptable
- report `% mapped entities found in drkg/embed/entities.tsv`
- enforce a minimum threshold for your experiment

3. Entity prefix sanity
- compound mapping should look like `Compound::...`
- gene mapping should look like `Gene::...`

4. Null-rate visibility
- report null key count and null mapped entity count

## Recommended command

```bash
python .agents/skills/drkg-knowledge-graph/scripts/validate_alignment_mapping.py \
  --mapping outputs/drkg_mapping_templates_smoke/compound_mapping_template.csv \
  --key-col SMILES \
  --entity-col kg_compound_id \
  --expected-prefix Compound:: \
  --min-coverage 0.7
```

Run a second pass for target/gene mapping with `--expected-prefix Gene::`.
