"""
Utilities for loading and querying the local DRKG knowledge graph.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DRKG_DIR = PROJECT_ROOT / "drkg"


def load_tsv_mapping(path: Path) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            name, idx = line.rstrip("\n").split("\t")
            mapping[name] = int(idx)
    return mapping


class DRKGLoader:
    """Lightweight loader for the local DRKG graph and embeddings."""

    def __init__(self, drkg_dir: Path = DRKG_DIR, mmap_mode: str = "r"):
        self.drkg_dir = Path(drkg_dir)
        self.mmap_mode = mmap_mode
        self._entity_to_id: Optional[Dict[str, int]] = None
        self._relation_to_id: Optional[Dict[str, int]] = None
        self._entity_embeddings = None
        self._relation_embeddings = None
        self._relation_glossary = None

    @property
    def triples_path(self) -> Path:
        return self.drkg_dir / "drkg.tsv"

    @property
    def entity_sources_path(self) -> Path:
        return self.drkg_dir / "entity2src.tsv"

    @property
    def relation_glossary_path(self) -> Path:
        return self.drkg_dir / "relation_glossary.tsv"

    @property
    def entity_ids_path(self) -> Path:
        return self.drkg_dir / "embed" / "entities.tsv"

    @property
    def relation_ids_path(self) -> Path:
        return self.drkg_dir / "embed" / "relations.tsv"

    @property
    def entity_embed_path(self) -> Path:
        return self.drkg_dir / "embed" / "DRKG_TransE_l2_entity.npy"

    @property
    def relation_embed_path(self) -> Path:
        return self.drkg_dir / "embed" / "DRKG_TransE_l2_relation.npy"

    def entity_to_id(self) -> Dict[str, int]:
        if self._entity_to_id is None:
            self._entity_to_id = load_tsv_mapping(self.entity_ids_path)
        return self._entity_to_id

    def relation_to_id(self) -> Dict[str, int]:
        if self._relation_to_id is None:
            self._relation_to_id = load_tsv_mapping(self.relation_ids_path)
        return self._relation_to_id

    def entity_embeddings(self):
        if self._entity_embeddings is None:
            self._entity_embeddings = np.load(self.entity_embed_path, mmap_mode=self.mmap_mode)
        return self._entity_embeddings

    def relation_embeddings(self):
        if self._relation_embeddings is None:
            self._relation_embeddings = np.load(self.relation_embed_path, mmap_mode=self.mmap_mode)
        return self._relation_embeddings

    def has_entity(self, entity_name: str) -> bool:
        return entity_name in self.entity_to_id()

    def has_relation(self, relation_name: str) -> bool:
        return relation_name in self.relation_to_id()

    def find_entities(
        self,
        text: str,
        entity_type: Optional[str] = None,
        limit: int = 20,
    ) -> List[str]:
        text = text.lower()
        prefix = f"{entity_type}::" if entity_type else None
        matches: List[str] = []
        for entity_name in self.entity_to_id():
            if prefix and not entity_name.startswith(prefix):
                continue
            if text in entity_name.lower():
                matches.append(entity_name)
                if len(matches) >= limit:
                    break
        return matches

    def get_entity_embedding(self, entity_name: str) -> np.ndarray:
        entity_id = self.entity_to_id()[entity_name]
        return np.asarray(self.entity_embeddings()[entity_id], dtype=np.float32)

    def get_relation_embedding(self, relation_name: str) -> np.ndarray:
        relation_id = self.relation_to_id()[relation_name]
        return np.asarray(self.relation_embeddings()[relation_id], dtype=np.float32)

    def get_entity_sources(self, entity_name: str) -> List[str]:
        with self.entity_sources_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if parts and parts[0] == entity_name:
                    return parts[1:]
        return []

    def relation_glossary(self) -> Dict[str, dict]:
        if self._relation_glossary is None:
            glossary: Dict[str, dict] = {}
            with self.relation_glossary_path.open("r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                for row in reader:
                    glossary[row["Relation-name"]] = row
            self._relation_glossary = glossary
        return self._relation_glossary

    def iter_triples(
        self,
        relation_filter: Optional[Sequence[str]] = None,
        entity_filter: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> Iterator[Tuple[str, str, str]]:
        relation_filter = set(relation_filter) if relation_filter else None
        entity_filter = set(entity_filter) if entity_filter else None

        yielded = 0
        with self.triples_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                head, relation, tail = line.rstrip("\n").split("\t")
                if relation_filter and relation not in relation_filter:
                    continue
                if entity_filter and head not in entity_filter and tail not in entity_filter:
                    continue
                yield head, relation, tail
                yielded += 1
                if limit is not None and yielded >= limit:
                    break

    def neighbors(
        self,
        entity_name: str,
        relation_filter: Optional[Sequence[str]] = None,
        limit: int = 20,
    ) -> List[Tuple[str, str, str]]:
        neighbors: List[Tuple[str, str, str]] = []
        for head, relation, tail in self.iter_triples(
            relation_filter=relation_filter,
            entity_filter=[entity_name],
        ):
            if head == entity_name:
                neighbors.append(("out", relation, tail))
            else:
                neighbors.append(("in", relation, head))
            if len(neighbors) >= limit:
                break
        return neighbors


if __name__ == "__main__":
    loader = DRKGLoader()
    print(f"Triples file: {loader.triples_path}")
    print(f"Entities: {len(loader.entity_to_id())}")
    print(f"Relations: {len(loader.relation_to_id())}")
    print(f"Entity embedding shape: {loader.entity_embeddings().shape}")
    print(f"Relation embedding shape: {loader.relation_embeddings().shape}")
