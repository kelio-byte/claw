# Relation Selection and Leakage

This file helps decide which DRKG relation families are suitable for DTI work and which ones are risky.

## Local Relation Counts Relevant to DTI

The current local DRKG copy contains at least these compound-gene relation counts:

| Relation | Count |
|---|---:|
| `bioarx::DrugHumGen:Compound:Gene` | 24,501 |
| `bioarx::DrugVirGen:Compound:Gene` | 1,165 |
| `DGIDB::INHIBITOR::Gene:Compound` | 5,971 |
| `DGIDB::ANTAGONIST::Gene:Compound` | 3,006 |
| `DGIDB::OTHER::Gene:Compound` | 11,070 |
| `DGIDB::AGONIST::Gene:Compound` | 3,012 |
| `DGIDB::BINDER::Gene:Compound` | 143 |
| `DGIDB::MODULATOR::Gene:Compound` | 243 |
| `DGIDB::BLOCKER::Gene:Compound` | 979 |
| `DGIDB::CHANNEL BLOCKER::Gene:Compound` | 352 |
| `DGIDB::ANTIBODY::Gene:Compound` | 188 |
| `DGIDB::POSITIVE ALLOSTERIC MODULATOR::Gene:Compound` | 618 |
| `DGIDB::ALLOSTERIC MODULATOR::Gene:Compound` | 317 |
| `DGIDB::ACTIVATOR::Gene:Compound` | 316 |
| `DGIDB::PARTIAL AGONIST::Gene:Compound` | 75 |
| `DRUGBANK::target::Compound:Gene` | 19,158 |
| `DRUGBANK::enzyme::Compound:Gene` | 4,923 |
| `DRUGBANK::carrier::Compound:Gene` | 720 |
| `Hetionet::CbG::Compound:Gene` | 11,571 |
| `Hetionet::CuG::Compound:Gene` | 18,756 |
| `Hetionet::CdG::Compound:Gene` | 21,102 |
| `INTACT::DIRECT INTERACTION::Compound:Gene` | 155 |
| `INTACT::PHYSICAL ASSOCIATION::Compound:Gene` | 203 |
| `INTACT::ASSOCIATION::Compound:Gene` | 1,447 |

## Leakage Risk Tiers

### Tier 1: Very high leakage risk

These are the most likely to overlap directly with DTI labels:

- `DRUGBANK::target::Compound:Gene`
- `Hetionet::CbG::Compound:Gene`
- `DGIDB::*::Gene:Compound`
- `INTACT::*::Compound:Gene`

If your prediction target is "does this drug interact with this target", these relations may encode the answer almost directly.

### Tier 2: Still sensitive, but more mechanistic

- `DRUGBANK::enzyme::Compound:Gene`
- `DRUGBANK::carrier::Compound:Gene`
- some literature-mined compound-gene relations

These can still be very informative, but they are less obviously identical to a standard binding label.

### Tier 3: Safer context

Indirect neighborhoods and embeddings often provide safer signals:

- compound-disease edges
- gene-gene edges
- pathway edges
- GO biological process / molecular function / cellular component context

These are useful when you want knowledge augmentation without directly reading the answer from a known pair edge.

## Recommended Usage Modes

### Exploratory or retrieval mode

Allowed:
- direct compound-gene relations
- source-aware relation flags
- pair lookup and explanation

Goal:
- inspect what the graph already knows
- explain known biology

### Fair predictive benchmark mode

Preferred:
- remove the most label-proximal relations
- rely more on entity embeddings and indirect context
- document exactly which relations were excluded

Goal:
- estimate whether KG context improves generalization, not whether the graph already stores the target label

## Practical Rule

If you would be embarrassed to reveal that the graph already contains the same pair as a known target edge, do not use that edge family in the benchmark feature set.
