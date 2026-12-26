#!/usr/bin/env python3
"""Evaluate hybrid semantic + lexical (BM25) RRF retrieval on the same dataset.

Reuses semantic_search.py for Gemini query embeddings and ranking,
hybrid_search.py for BM25 + RRF fusion, and evaluate_retrieval.py for dataset
validation and identical metric calculations against retrieval_eval.json.

Default --reference-* values are the user-provided live semantic baseline:
Recall@5=0.6129, Precision@5=0.6000, MRR=1.0000, nDCG@5=0.7935.
Cosine similarity, BM25 scores, and RRF scores are ranking signals only;
relevance grades come solely from the manual labels in retrieval_eval.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import evaluate_retrieval as ev
import hybrid_search as hs
import semantic_search

TOP_K = ev.TOP_K


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare semantic-only, lexical-only, and hybrid (RRF) retrieval on retrieval_eval.json."
    )
    parser.add_argument("--dataset", default=str(ev.DEFAULT_DATASET), help="Path to evaluation dataset JSON.")
    parser.add_argument(
        "--data",
        default=str(semantic_search.EMBEDDED_CHUNKS_PATH),
        help="Path to embedded chunks JSONL.",
    )
    parser.add_argument("--rrf-k", type=int, default=hs.DEFAULT_RRF_K, help="RRF constant (default: 60).")
    parser.add_argument("--k1", type=float, default=hs.DEFAULT_BM25_K1, help="BM25 k1 (default: 1.5).")
    parser.add_argument("--b", type=float, default=hs.DEFAULT_BM25_B, help="BM25 b (default: 0.75).")
    parser.add_argument("--semantic-weight", type=float, default=1.0, help="RRF semantic weight (default: 1.0).")
    parser.add_argument("--lexical-weight", type=float, default=1.0, help="RRF lexical weight (default: 1.0).")
    parser.add_argument("--reference-recall", type=float, default=0.6129, help="Reference live Recall@5.")
    parser.add_argument("--reference-precision", type=float, default=0.6000, help="Reference live Precision@5.")
    parser.add_argument("--reference-mrr", type=float, default=1.0000, help="Reference live MRR.")
    parser.add_argument("--reference-ndcg", type=float, default=0.7935, help="Reference live nDCG@5.")
    return parser.parse_args()


def aggregate(results: list[dict[str, Any]]) -> dict[str, float]:
    count = len(results)
    return {
        "recall": sum(item["recall"] for item in results) / count,
        "precision": sum(item["precision"] for item in results) / count,
        "mrr": sum(item["mrr"] for item in results) / count,
        "ndcg": sum(item["ndcg"] for item in results) / count,
    }


def print_metrics_table(metrics: dict[str, dict[str, float]]) -> None:
    header = f"{'System':<14} {'Recall@5':>10} {'Precision@5':>12} {'MRR':>10} {'nDCG@5':>10}"
    print("  " + header)
    print("  " + "-" * len(header))
    for name, values in metrics.items():
        print(
            f"  {name:<14} {values['recall']:>10.4f} {values['precision']:>12.4f} "
            f"{values['mrr']:>10.4f} {values['ndcg']:>10.4f}"
        )


def print_deltas(label: str, hybrid: dict[str, float], reference: dict[str, float]) -> None:
    print(f"\n  Hybrid delta vs {label}:")
    for key, display in [
        ("recall", "Recall@5"),
        ("precision", "Precision@5"),
        ("mrr", "MRR"),
        ("ndcg", "nDCG@5"),
    ]:
        delta = hybrid[key] - reference[key]
        print(f"    {display:<13} {delta:+.4f}")


def main() -> int:
    args = parse_args()
    if args.rrf_k <= 0:
        ev.eprint("--rrf-k must be positive.")
        return 2
    if args.k1 <= 0:
        ev.eprint("--k1 must be positive.")
        return 2
    if not 0.0 <= args.b <= 1.0:
        ev.eprint("--b must be between 0 and 1.")
        return 2
    if args.semantic_weight < 0 or args.lexical_weight < 0:
        ev.eprint("RRF weights must be non-negative.")
        return 2
    if args.semantic_weight == 0 and args.lexical_weight == 0:
        ev.eprint("At least one RRF weight must be positive.")
        return 2

    try:
        api_key = semantic_search.load_api_key()
    except RuntimeError as error:
        ev.eprint(str(error))
        return 1

    try:
        chunks = semantic_search.load_embedded_chunks(Path(args.data))
    except (FileNotFoundError, ValueError, OSError) as error:
        ev.eprint(f"Failed to load embedded chunks: {error}")
        return 1

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        ev.eprint("Failed to load embedded chunks: duplicate chunk_id values found.")
        return 1
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}

    try:
        dataset = ev.load_dataset(Path(args.dataset), set(chunk_ids))
    except (FileNotFoundError, ValueError, OSError) as error:
        ev.eprint(f"Failed to load evaluation dataset: {error}")
        return 1

    try:
        lexical_index = hs.build_lexical_index(chunks, k1=args.k1, b=args.b)
    except ValueError as error:
        ev.eprint(f"Failed to build lexical index: {error}")
        return 1

    print(f"Evaluation dataset: {args.dataset}")
    print(f"Embedded chunks: {args.data} ({len(chunks)} chunks)")
    print(
        f"Semantic: {semantic_search.MODEL} ({semantic_search.TASK_TYPE}, "
        f"{semantic_search.EXPECTED_DIMENSIONS} dims)"
    )
    print(
        f"Lexical: BM25 (k1={args.k1}, b={args.b}) | "
        f"RRF k={args.rrf_k}, weights semantic={args.semantic_weight}, lexical={args.lexical_weight}"
    )
    print(f"Queries to evaluate: {len(dataset)} (top-{TOP_K})")
    print("Reference live semantic baseline (user-provided): "
          f"Recall@5={args.reference_recall:.4f}, Precision@5={args.reference_precision:.4f}, "
          f"MRR={args.reference_mrr:.4f}, nDCG@5={args.reference_ndcg:.4f}")

    semantic_results: list[dict[str, Any]] = []
    lexical_results: list[dict[str, Any]] = []
    hybrid_results: list[dict[str, Any]] = []

    for entry in dataset:
        try:
            query_embedding = semantic_search.embed_query(entry["query"], api_key)
            semantic_ranked = semantic_search.rank_chunks(query_embedding, chunks, len(chunks))
        except (RuntimeError, ValueError, OSError) as error:
            ev.eprint(f"Retrieval error for query '{entry['query_id']}': {error}")
            return 1

        try:
            lexical_ranked = hs.lexical_search(entry["query"], lexical_index)
            hybrid_ranked = hs.rrf_fuse(
                semantic_ranked,
                lexical_ranked,
                rrf_k=args.rrf_k,
                semantic_weight=args.semantic_weight,
                lexical_weight=args.lexical_weight,
            )
        except (ValueError, KeyError, TypeError) as error:
            ev.eprint(f"Fusion error for query '{entry['query_id']}': {error}")
            return 1

        sem_eval = ev.evaluate_query(entry, semantic_ranked[:TOP_K], TOP_K)
        lex_eval = ev.evaluate_query(entry, lexical_ranked[:TOP_K], TOP_K)
        hyb_eval = ev.evaluate_query(entry, hybrid_ranked[:TOP_K], TOP_K)
        semantic_results.append(sem_eval)
        lexical_results.append(lex_eval)
        hybrid_results.append(hyb_eval)

        print(f"\n[{entry['query_id']}] {entry['query']}")
        print_metrics_table(
            {
                "semantic": sem_eval,
                "lexical": lex_eval,
                "hybrid": hyb_eval,
            }
        )
        ev.print_query_report(hyb_eval, chunk_map, TOP_K)

    semantic_agg = aggregate(semantic_results)
    lexical_agg = aggregate(lexical_results)
    hybrid_agg = aggregate(hybrid_results)

    print("\n" + "=" * 72)
    print("Aggregate metrics (mean over queries)")
    print_metrics_table(
        {
            "semantic": semantic_agg,
            "lexical": lexical_agg,
            "hybrid": hybrid_agg,
        }
    )
    print_deltas("live semantic run", hybrid_agg, semantic_agg)
    print_deltas("reference baseline", hybrid_agg, {
        "recall": args.reference_recall,
        "precision": args.reference_precision,
        "mrr": args.reference_mrr,
        "ndcg": args.reference_ndcg,
    })
    print("=" * 72)
    ev.print_aggregate_report(hybrid_results, TOP_K)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
