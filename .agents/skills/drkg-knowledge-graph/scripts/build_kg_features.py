"""
Build DRKG-derived pair features for rows that already contain mapped DRKG IDs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from load_drkg import DRKGLoader


DEFAULT_RELATIONS = [
    "bioarx::DrugHumGen:Compound:Gene",
    "bioarx::DrugVirGen:Compound:Gene",
    "DGIDB::INHIBITOR::Gene:Compound",
    "DGIDB::ANTAGONIST::Gene:Compound",
    "DGIDB::OTHER::Gene:Compound",
    "DGIDB::AGONIST::Gene:Compound",
    "DGIDB::BINDER::Gene:Compound",
    "DGIDB::MODULATOR::Gene:Compound",
    "DGIDB::BLOCKER::Gene:Compound",
    "DGIDB::CHANNEL BLOCKER::Gene:Compound",
    "DGIDB::ANTIBODY::Gene:Compound",
    "DGIDB::POSITIVE ALLOSTERIC MODULATOR::Gene:Compound",
    "DGIDB::ALLOSTERIC MODULATOR::Gene:Compound",
    "DGIDB::ACTIVATOR::Gene:Compound",
    "DGIDB::PARTIAL AGONIST::Gene:Compound",
    "DRUGBANK::target::Compound:Gene",
    "DRUGBANK::enzyme::Compound:Gene",
    "DRUGBANK::carrier::Compound:Gene",
    "Hetionet::CbG::Compound:Gene",
    "Hetionet::CuG::Compound:Gene",
    "Hetionet::CdG::Compound:Gene",
    "INTACT::DIRECT INTERACTION::Compound:Gene",
    "INTACT::PHYSICAL ASSOCIATION::Compound:Gene",
    "INTACT::ASSOCIATION::Compound:Gene",
]


def sanitize_feature_name(name: str) -> str:
    return (
        name.replace("::", "__")
        .replace(":", "_")
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("-", "minus")
        .replace("/", "_")
    )


def resolve_relations(
    include_relations: Optional[Sequence[str]] = None,
    exclude_relations: Optional[Iterable[str]] = None,
) -> List[str]:
    relations = list(include_relations or DEFAULT_RELATIONS)
    excluded = set(exclude_relations or [])
    return [relation for relation in relations if relation not in excluded]


class DRKGPairFeatureBuilder:
    """Create pair-level features for mapped compound-gene rows."""

    def __init__(self, relations: Optional[Sequence[str]] = None):
        self.loader = DRKGLoader()
        self.relations = list(relations or DEFAULT_RELATIONS)
        self._pair_relations: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        self._compound_degree: Counter = Counter()
        self._gene_degree: Counter = Counter()
        self._pair_index_ready = False

    def _build_pair_index(self):
        if self._pair_index_ready:
            return

        for head, relation, tail in self.loader.iter_triples(relation_filter=self.relations):
            head_type = head.split("::", 1)[0]
            tail_type = tail.split("::", 1)[0]
            if {head_type, tail_type} != {"Compound", "Gene"}:
                continue

            if head_type == "Compound":
                compound_entity, gene_entity = head, tail
            else:
                compound_entity, gene_entity = tail, head

            self._pair_relations[(compound_entity, gene_entity)].add(relation)
            self._compound_degree[compound_entity] += 1
            self._gene_degree[gene_entity] += 1

        self._pair_index_ready = True

    def feature_names(self) -> List[str]:
        names: List[str] = []
        names.extend(f"kg_compound_emb_{idx}" for idx in range(400))
        names.extend(f"kg_gene_emb_{idx}" for idx in range(400))
        names.extend(f"kg_abs_diff_{idx}" for idx in range(400))
        names.extend(f"kg_prod_{idx}" for idx in range(400))
        names.extend(
            [
                "kg_compound_known",
                "kg_gene_known",
                "kg_pair_known",
                "kg_compound_degree",
                "kg_gene_degree",
                "kg_relation_count",
            ]
        )
        names.extend(f"kg_rel_{sanitize_feature_name(relation)}" for relation in self.relations)
        return names

    def _entity_embedding(self, entity_name: str) -> Tuple[np.ndarray, float]:
        if entity_name and self.loader.has_entity(entity_name):
            return self.loader.get_entity_embedding(entity_name), 1.0
        return np.zeros(400, dtype=np.float32), 0.0

    def build_feature_vector(self, compound_entity: str, gene_entity: str) -> np.ndarray:
        self._build_pair_index()

        compound_emb, compound_known = self._entity_embedding(compound_entity)
        gene_emb, gene_known = self._entity_embedding(gene_entity)
        pair_relations = self._pair_relations.get((compound_entity, gene_entity), set())
        pair_known = 1.0 if pair_relations else 0.0

        relation_flags = np.array(
            [1.0 if relation in pair_relations else 0.0 for relation in self.relations],
            dtype=np.float32,
        )
        scalar_features = np.array(
            [
                compound_known,
                gene_known,
                pair_known,
                float(self._compound_degree.get(compound_entity, 0)),
                float(self._gene_degree.get(gene_entity, 0)),
                float(len(pair_relations)),
            ],
            dtype=np.float32,
        )

        return np.concatenate(
            [
                compound_emb,
                gene_emb,
                np.abs(compound_emb - gene_emb),
                compound_emb * gene_emb,
                scalar_features,
                relation_flags,
            ]
        ).astype(np.float32)

    def transform_dataframe(
        self,
        frame: pd.DataFrame,
        compound_col: str = "kg_compound_id",
        gene_col: str = "kg_gene_id",
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        missing_columns = [column for column in [compound_col, gene_col] if column not in frame.columns]
        if missing_columns:
            raise ValueError(
                f"Missing required mapped ID columns: {missing_columns}. "
                "Add DRKG-aligned columns before building KG pair features."
            )

        feature_rows = [
            self.build_feature_vector(str(row[compound_col]), str(row[gene_col]))
            for _, row in frame.iterrows()
        ]
        feature_matrix = np.vstack(feature_rows).astype(np.float32)

        compound_known = float((feature_matrix[:, 1600] == 1.0).mean())
        gene_known = float((feature_matrix[:, 1601] == 1.0).mean())
        pair_known = float((feature_matrix[:, 1602] == 1.0).mean())

        report = {
            "n_rows": int(len(frame)),
            "n_features": int(feature_matrix.shape[1]),
            "compound_coverage": compound_known,
            "gene_coverage": gene_known,
            "pair_relation_coverage": pair_known,
            "n_selected_relations": int(len(self.relations)),
        }
        return feature_matrix, report


def parse_relation_list(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="Build DRKG pair features for mapped DTI rows.")
    parser.add_argument("--input", required=True, help="CSV file containing mapped DRKG entity IDs.")
    parser.add_argument("--output", required=True, help="Output .npy path for the feature matrix.")
    parser.add_argument("--compound-col", default="kg_compound_id")
    parser.add_argument("--gene-col", default="kg_gene_id")
    parser.add_argument(
        "--include-relations",
        help="Comma-separated relation names to include. Defaults to a curated compound-gene set.",
    )
    parser.add_argument(
        "--exclude-relations",
        help="Comma-separated relation names to remove from the selected set.",
    )
    args = parser.parse_args()

    include_relations = parse_relation_list(args.include_relations)
    exclude_relations = parse_relation_list(args.exclude_relations)
    relations = resolve_relations(include_relations=include_relations, exclude_relations=exclude_relations)

    frame = pd.read_csv(args.input)
    builder = DRKGPairFeatureBuilder(relations=relations)
    feature_matrix, report = builder.transform_dataframe(
        frame,
        compound_col=args.compound_col,
        gene_col=args.gene_col,
    )

    output_path = Path(args.output)
    np.save(output_path, feature_matrix)

    feature_name_path = output_path.with_suffix(".feature_names.txt")
    feature_name_path.write_text("\n".join(builder.feature_names()) + "\n", encoding="utf-8")

    report_path = output_path.with_suffix(".coverage.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved features to: {output_path}")
    print(f"Saved feature names to: {feature_name_path}")
    print(f"Saved coverage report to: {report_path}")


if __name__ == "__main__":
    main()
