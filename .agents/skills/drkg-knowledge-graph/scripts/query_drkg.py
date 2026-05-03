"""
CLI helper for lightweight DRKG inspection.
"""

from __future__ import annotations

import argparse

from load_drkg import DRKGLoader


def normalize_entity_name(entity: str, entity_type: str | None) -> str:
    if "::" in entity or not entity_type:
        return entity
    return f"{entity_type}::{entity}"


def main():
    parser = argparse.ArgumentParser(description="Inspect the local DRKG graph.")
    parser.add_argument("--entity", help="Exact entity name or bare identifier.")
    parser.add_argument("--contains", help="Substring search over entity names.")
    parser.add_argument("--type", dest="entity_type", help="Entity type prefix such as Compound or Gene.")
    parser.add_argument("--neighbors", type=int, default=10, help="How many neighbors to show for --entity.")
    parser.add_argument("--limit", type=int, default=10, help="How many matches to show for --contains.")
    parser.add_argument("--relations", help="Comma-separated relation filter for neighbor queries.")
    parser.add_argument(
        "--show-sources",
        action="store_true",
        help="Show entity source provenance when using --entity.",
    )
    args = parser.parse_args()

    loader = DRKGLoader()
    relation_filter = None
    if args.relations:
        relation_filter = [item.strip() for item in args.relations.split(",") if item.strip()]

    if args.contains:
        matches = loader.find_entities(args.contains, entity_type=args.entity_type, limit=args.limit)
        for match in matches:
            print(match)
        return

    if not args.entity:
        parser.error("Use --entity or --contains.")

    entity_name = normalize_entity_name(args.entity, args.entity_type)
    if not loader.has_entity(entity_name):
        print(f"Entity not found: {entity_name}")
        suggestions = loader.find_entities(args.entity, entity_type=args.entity_type, limit=args.limit)
        if suggestions:
            print("Closest matches:")
            for item in suggestions:
                print(f"  {item}")
        return

    print(f"Entity: {entity_name}")
    print(f"Embedding shape: {loader.get_entity_embedding(entity_name).shape}")

    if args.show_sources:
        sources = loader.get_entity_sources(entity_name)
        if sources:
            print("Sources:")
            for src in sources:
                print(f"  {src}")

    neighbors = loader.neighbors(entity_name, relation_filter=relation_filter, limit=args.neighbors)
    if neighbors:
        print("Neighbors:")
        for direction, relation, other in neighbors:
            arrow = "->" if direction == "out" else "<-"
            print(f"  {arrow} {relation} {other}")


if __name__ == "__main__":
    main()
