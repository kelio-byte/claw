"""
Rank candidate drugs for a single target using a saved recommender model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from recommendation_common import (
    build_feature_matrices,
    load_drugbank_candidate_panel,
    load_model_bundle,
)


def load_target_sequence(args) -> str:
    if args.target_sequence:
        return args.target_sequence.strip()
    if args.target_sequence_file:
        return Path(args.target_sequence_file).read_text(encoding="utf-8").strip()
    raise ValueError("Provide either --target-sequence or --target-sequence-file.")


def load_candidates(args) -> pd.DataFrame:
    if args.candidates_csv:
        return pd.read_csv(args.candidates_csv)
    if args.drugbank_fold is not None:
        return load_drugbank_candidate_panel(args.drugbank_fold)
    raise ValueError("Provide either --candidates-csv or --drugbank-fold.")


def score_candidates(args):
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model_dir = Path(args.model_dir)
    model, metadata = load_model_bundle(model_dir=model_dir, device=device)

    target_sequence = load_target_sequence(args)
    candidates = load_candidates(args).copy()

    smiles_col = args.smiles_col
    if smiles_col not in candidates.columns:
        raise ValueError(f"Missing smiles column '{smiles_col}' in candidate file.")

    if args.drop_duplicate_smiles:
        candidates = candidates.drop_duplicates(subset=[smiles_col]).reset_index(drop=True)

    target_col = "__query_target_sequence__"
    candidates[target_col] = target_sequence

    drug_features, protein_features = build_feature_matrices(
        candidates.rename(columns={smiles_col: "SMILES", target_col: "Target Sequence"}),
        drug_bits=int(metadata["drug_bits"]),
        protein_max_length=int(metadata["protein_max_length"]),
    )

    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(drug_features).float(),
        torch.from_numpy(protein_features).float(),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    all_scores = []
    with torch.no_grad():
        for drug_batch, protein_batch in loader:
            scores = model(drug_batch.to(device), protein_batch.to(device))
            all_scores.extend(scores.cpu().numpy().reshape(-1).tolist())

    ranking = candidates.drop(columns=[target_col]).copy()
    ranking["model_score"] = all_scores
    ranking["score_type"] = metadata.get("score_name", "model_score")
    ranking["target_length"] = len(target_sequence)
    ranking = ranking.sort_values("model_score", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", ranking.index + 1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output_path, index=False)

    print(f"Saved ranking to: {output_path}")
    print(f"Score type: {metadata.get('score_name', 'model_score')}")
    print(ranking.head(args.topk).to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rank candidate drugs for one target with a saved recommender model."
    )
    parser.add_argument("--model-dir", required=True, help="Directory containing model.pt and metadata.json.")
    parser.add_argument("--target-sequence", help="Raw protein sequence for the query target.")
    parser.add_argument("--target-sequence-file", help="Text file containing the protein sequence.")
    parser.add_argument("--candidates-csv", help="Candidate CSV containing a SMILES column.")
    parser.add_argument("--drugbank-fold", type=int, help="Use unique SMILES from one DrugBank fold as the candidate pool.")
    parser.add_argument("--smiles-col", default="SMILES")
    parser.add_argument("--output", required=True, help="Output CSV path for the sorted ranking.")
    parser.add_argument("--topk", type=int, default=20, help="Number of top rows to print in the console preview.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--drop-duplicate-smiles", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


if __name__ == "__main__":
    score_candidates(parse_args())
