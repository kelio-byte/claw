"""
Validate alignment mapping quality before KG feature extraction.

Usage:
    python validate_alignment_mapping.py --mapping compound_mapping.csv --key-col SMILES --entity-col kg_compound_id --expected-prefix Compound::
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd

from load_drkg import DRKGLoader


def validate_mapping(
    mapping_path: Path,
    key_col: str,
    entity_col: str,
    expected_prefix: str | None,
    min_coverage: float,
) -> Dict:
    df = pd.read_csv(mapping_path)

    missing_cols = [col for col in [key_col, entity_col] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {mapping_path}: {missing_cols}")

    key_null = int(df[key_col].isna().sum())
    entity_null = int(df[entity_col].isna().sum())

    keyed = df[[key_col, entity_col]].copy()
    keyed = keyed.dropna(subset=[key_col])
    keyed[key_col] = keyed[key_col].astype(str)
    keyed[entity_col] = keyed[entity_col].astype(str)

    duplicate_rows = int(keyed.duplicated().sum())

    grouped = keyed.groupby(key_col)[entity_col]
    conflicting_keys = grouped.nunique(dropna=True)
    conflicting_keys = conflicting_keys[conflicting_keys > 1]
    n_conflicting_keys = int(conflicting_keys.shape[0])

    loader = DRKGLoader()
    non_null_entities = keyed[entity_col][keyed[entity_col].notna() & (keyed[entity_col] != "nan")]
    unique_entities = sorted(non_null_entities.unique().tolist())
    in_drkg = [entity for entity in unique_entities if loader.has_entity(entity)]
    coverage = float(len(in_drkg) / max(len(unique_entities), 1))

    bad_prefix_count = 0
    if expected_prefix:
        bad_prefix_count = int((~non_null_entities.str.startswith(expected_prefix)).sum())

    report = {
        "mapping_path": str(mapping_path),
        "key_col": key_col,
        "entity_col": entity_col,
        "n_rows": int(len(df)),
        "n_key_null": key_null,
        "n_entity_null": entity_null,
        "n_duplicate_rows": duplicate_rows,
        "n_conflicting_keys": n_conflicting_keys,
        "sample_conflicting_keys": conflicting_keys.head(10).to_dict(),
        "n_unique_entities": int(len(unique_entities)),
        "n_entities_found_in_drkg": int(len(in_drkg)),
        "entity_coverage_in_drkg": coverage,
        "expected_prefix": expected_prefix,
        "n_bad_prefix_rows": bad_prefix_count,
        "meets_min_coverage": bool(coverage >= min_coverage),
    }

    report["issues"] = []
    if key_null > 0:
        report["issues"].append(f"null_keys:{key_null}")
    if entity_null > 0:
        report["issues"].append(f"null_entities:{entity_null}")
    if n_conflicting_keys > 0:
        report["issues"].append(f"conflicting_key_mappings:{n_conflicting_keys}")
    if expected_prefix and bad_prefix_count > 0:
        report["issues"].append(f"bad_entity_prefix:{bad_prefix_count}")
    if coverage < min_coverage:
        report["issues"].append(f"coverage_below_threshold:{coverage:.4f}<{min_coverage}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Validate mapping quality against local DRKG entities.")
    parser.add_argument("--mapping", type=Path, required=True, help="Mapping CSV path")
    parser.add_argument("--key-col", required=True, help="Source key column, e.g., SMILES or Target Sequence")
    parser.add_argument("--entity-col", required=True, help="Mapped DRKG entity column, e.g., kg_compound_id")
    parser.add_argument("--expected-prefix", default="", help="Optional prefix guard, e.g., Compound:: or Gene::")
    parser.add_argument("--min-coverage", type=float, default=0.7, help="Minimum acceptable DRKG entity coverage")
    parser.add_argument("--fail-on-issues", action="store_true", help="Exit with code 2 if issues are found")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional output path for JSON report")
    args = parser.parse_args()

    if not (0.0 <= args.min_coverage <= 1.0):
        raise ValueError(f"min_coverage must be in [0, 1], got {args.min_coverage}")

    report = validate_mapping(
        mapping_path=args.mapping,
        key_col=args.key_col,
        entity_col=args.entity_col,
        expected_prefix=args.expected_prefix or None,
        min_coverage=args.min_coverage,
    )

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.fail_on_issues and report["issues"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
