# Mapping and Alignment

The current local resources do not give you a direct join key between the DrugBank fold CSVs and DRKG.

## Current Reality

### DrugBank fold CSVs

Current rows look like:
- `SMILES`
- `Target Sequence`
- `Label`

### DRKG entities

Relevant entity formats include:
- `Compound::DB00997`
- `Compound::CHEMBL12345`
- `Compound::MESH:C000000`
- `Gene::1956`

That means the DTI rows are sequence and structure centric, while DRKG is identifier centric.

## Recommended Alignment Columns

Before KG-enhanced feature extraction, add explicit columns such as:

- `kg_compound_id`
- `kg_gene_id`
- `compound_source_id`
- `gene_source_id`
- `compound_mapping_confidence`
- `gene_mapping_confidence`

Use exact DRKG entity names when possible, for example:
- `kg_compound_id = Compound::DB00997`
- `kg_gene_id = Gene::1956`

## Compound-Side Strategy

Best case:
- the upstream dataset already has DrugBank IDs
- map directly to `Compound::DBxxxx`

If the dataset only has SMILES:
- canonicalize SMILES first
- recover DrugBank or equivalent compound identifiers from a curated mapping table
- do not assume one raw SMILES string uniquely identifies one DRKG compound without normalization

## Gene-Side Strategy

Best case:
- the upstream dataset already has Entrez Gene IDs
- map directly to `Gene::<entrez_id>`

If the dataset only has protein sequences:
- use a trusted sequence-to-identifier mapping workflow outside this repo
- prefer stable target IDs first, then map to Entrez Gene IDs
- be careful with isoforms, synonyms, and one-to-many mappings

## Validation Checks

After alignment:

- confirm `kg_compound_id` exists in `drkg/embed/entities.tsv`
- confirm `kg_gene_id` exists in `drkg/embed/entities.tsv`
- report compound coverage and gene coverage separately
- inspect ambiguous mappings instead of silently forcing them
- detect key conflicts explicitly:
  - one `SMILES` mapping to multiple `kg_compound_id`
  - one target key mapping to multiple `kg_gene_id`
- validate prefixes where applicable:
  - compounds should look like `Compound::...`
  - genes should look like `Gene::...`

Recommended command:

```bash
python .agents/skills/drkg-knowledge-graph/scripts/validate_alignment_mapping.py \
  --mapping <mapping.csv> \
  --key-col <source_key_column> \
  --entity-col <kg_entity_column> \
  --min-coverage 0.7
```

## What To Do If Alignment Is Missing

If mapped IDs are unavailable:

- you can still inspect DRKG entities and relations
- you can still design a future KG-enhanced pipeline
- but you should not pretend row-level KG features are already available

In that case, the correct next step is to create or import an alignment table first.
