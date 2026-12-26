#!/usr/bin/env python3
"""Repeatable evaluation harness for semantic_search.py.

Loads graded relevance judgements from retrieval_eval.json, obtains query
embeddings via semantic_search.embed_query (Gemini RETRIEVAL_QUERY), ranks
chunks via semantic_search.rank_chunks over stored embeddings from
embedded_chunks.jsonl, and reports Recall@5, Precision@5, MRR, and nDCG@5.

Relevance convention (see retrieval_eval.json):
  2 = directly answers the query; 1 = supporting context; omitted/0 = not relevant.
  Grades are manual judgements based on chunk text alone. Cosine similarity from
  the retriever is a ranking signal and is NEVER treated as ground-truth relevance.
  Recall@5, Precision@5, and MRR binarize grades at >= 1; nDCG@5 uses gains
  (2 ** grade - 1) with log2(rank + 1) discount.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import semantic_search

DEFAULT_DATASET = Path("retrieval_eval.json")
TOP_K = 5
VALID_GRADES = (0, 1, 2)


def eprint(message: str) -> None:
    semantic_search.eprint(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate semantic_search.py retrieval against graded relevance judgements."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help=f"Path to evaluation dataset JSON (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--data",
        default=str(semantic_search.EMBEDDED_CHUNKS_PATH),
        help="Path to embedded chunks JSONL (default: embedded_chunks.jsonl).",
    )
    return parser.parse_args()


def load_dataset(path: Path, known_chunk_ids: set[str]) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset path is not a file: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed evaluation dataset JSON ({exc.msg} at line {exc.lineno}).") from exc
    except OSError as exc:
        raise OSError(f"Could not read evaluation dataset {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Evaluation dataset root must be a JSON object.")
    convention = data.get("relevance_convention")
    if convention is not None and not isinstance(convention, dict):
        raise ValueError("'relevance_convention' must be a JSON object when present.")

    queries = data.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Evaluation dataset must contain a non-empty 'queries' list.")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for index, entry in enumerate(queries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Query entry {index} must be a JSON object.")

        query_id = entry.get("query_id")
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError(f"Query entry {index}: 'query_id' must be a non-empty string.")
        if query_id in seen_ids:
            raise ValueError(f"Duplicate query_id in dataset: {query_id}")
        seen_ids.add(query_id)

        query_text = entry.get("query")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError(f"Query '{query_id}': 'query' must be a non-empty string.")

        relevance = entry.get("relevance")
        if not isinstance(relevance, dict) or not relevance:
            raise ValueError(f"Query '{query_id}': 'relevance' must be a non-empty object.")

        clean_relevance: dict[str, int] = {}
        for chunk_id, grade in relevance.items():
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"Query '{query_id}': relevance key must be a non-empty chunk ID.")
            if chunk_id not in known_chunk_ids:
                raise ValueError(
                    f"Query '{query_id}': relevance references unknown chunk ID '{chunk_id}'."
                )
            if isinstance(grade, bool) or not isinstance(grade, int) or grade not in VALID_GRADES:
                raise ValueError(
                    f"Query '{query_id}': relevance grade for '{chunk_id}' must be an integer "
                    f"in {list(VALID_GRADES)}."
                )
            clean_relevance[chunk_id] = grade

        if not any(grade >= 1 for grade in clean_relevance.values()):
            raise ValueError(
                f"Query '{query_id}': at least one chunk must have relevance grade >= 1."
            )

        validated.append(
            {
                "query_id": query_id,
                "query": query_text,
                "relevance": clean_relevance,
            }
        )

    return validated


def dcg(grades: list[int]) -> float:
    return sum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
        if grade > 0
    )


def evaluate_query(
    entry: dict[str, Any],
    retrieved: list[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    relevance: dict[str, int] = entry["relevance"]
    relevant_count = sum(1 for grade in relevance.values() if grade >= 1)
    retrieved_ids = [item["chunk"]["chunk_id"] for item in retrieved]
    retrieved_grades = [relevance.get(chunk_id, 0) for chunk_id in retrieved_ids]

    hits = sum(1 for grade in retrieved_grades if grade >= 1)
    recall_at_k = hits / relevant_count if relevant_count else 0.0
    precision_at_k = hits / len(retrieved_ids) if retrieved_ids else 0.0

    first_hit_rank = next(
        (rank for rank, grade in enumerate(retrieved_grades, start=1) if grade >= 1),
        None,
    )
    mrr = 1.0 / first_hit_rank if first_hit_rank is not None else 0.0

    ideal_grades = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal_grades)
    actual_dcg = dcg(retrieved_grades[:k])
    ndcg_at_k = actual_dcg / ideal_dcg if ideal_dcg > 0.0 else 0.0

    missed = [
        {"chunk_id": chunk_id, "grade": grade}
        for chunk_id, grade in sorted(relevance.items())
        if grade >= 1 and chunk_id not in set(retrieved_ids)
    ]

    return {
        "query_id": entry["query_id"],
        "query": entry["query"],
        "recall": recall_at_k,
        "precision": precision_at_k,
        "mrr": mrr,
        "ndcg": ndcg_at_k,
        "hits": hits,
        "relevant_count": relevant_count,
        "retrieved": [
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "grade": grade,
                "similarity": item["score"],
            }
            for rank, (chunk_id, grade, item) in enumerate(
                zip(retrieved_ids, retrieved_grades, retrieved), start=1
            )
        ],
        "missed": missed,
    }


def print_query_report(result: dict[str, Any], chunk_map: dict[str, dict[str, Any]], k: int) -> None:
    print(f"\n[{result['query_id']}] {result['query']}")
    print(
        f"  Recall@{k}: {result['recall']:.4f}  "
        f"Precision@{k}: {result['precision']:.4f}  "
        f"MRR: {result['mrr']:.4f}  "
        f"nDCG@{k}: {result['ndcg']:.4f}"
    )
    print(f"  Relevant chunks found: {result['hits']}/{result['relevant_count']}")
    for row in result["retrieved"]:
        print(
            f"    #{row['rank']} {row['chunk_id']} "
            f"| sim={row['similarity']:.6f} | judged_grade={row['grade']}"
        )
    if result["missed"]:
        print("  Missed relevant chunks (outside top 5):")
        for item in result["missed"]:
            chunk = chunk_map.get(item["chunk_id"])
            location = ""
            if chunk:
                location = f" | {chunk['source_file']} p.{chunk['page_number']}"
            print(f"    - {item['chunk_id']} (grade {item['grade']}){location}")
    else:
        print("  Missed relevant chunks: none")


def print_aggregate_report(results: list[dict[str, Any]], k: int) -> None:
    count = len(results)
    mean_recall = sum(item["recall"] for item in results) / count
    mean_precision = sum(item["precision"] for item in results) / count
    mean_mrr = sum(item["mrr"] for item in results) / count
    mean_ndcg = sum(item["ndcg"] for item in results) / count
    total_missed = sum(len(item["missed"]) for item in results)

    print("\n" + "=" * 72)
    print(f"Aggregate metrics over {count} queries")
    print(f"  Mean Recall@{k}:     {mean_recall:.4f}")
    print(f"  Mean Precision@{k}:  {mean_precision:.4f}")
    print(f"  Mean MRR:            {mean_mrr:.4f}")
    print(f"  Mean nDCG@{k}:       {mean_ndcg:.4f}")
    print(f"  Total missed relevant chunks: {total_missed}")
    print("=" * 72)
    print("Note: cosine similarity ranks results; relevance grades are manual judgements.")


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset)
    data_path = Path(args.data)

    try:
        api_key = semantic_search.load_api_key()
    except RuntimeError as error:
        eprint(str(error))
        return 1

    try:
        chunks = semantic_search.load_embedded_chunks(data_path)
    except (FileNotFoundError, ValueError, OSError) as error:
        eprint(f"Failed to load embedded chunks: {error}")
        return 1

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        eprint("Failed to load embedded chunks: duplicate chunk_id values found.")
        return 1
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}

    try:
        dataset = load_dataset(dataset_path, set(chunk_ids))
    except (FileNotFoundError, ValueError, OSError) as error:
        eprint(f"Failed to load evaluation dataset: {error}")
        return 1

    print(f"Evaluation dataset: {dataset_path}")
    print(f"Embedded chunks: {data_path} ({len(chunks)} chunks)")
    print(f"Retriever: {semantic_search.MODEL} | task={semantic_search.TASK_TYPE} | top-{TOP_K}")
    print(f"Queries to evaluate: {len(dataset)}")

    results: list[dict[str, Any]] = []
    for entry in dataset:
        try:
            query_embedding = semantic_search.embed_query(entry["query"], api_key)
        except (RuntimeError, ValueError, OSError) as error:
            eprint(f"Retrieval error for query '{entry['query_id']}' while embedding query: {error}")
            return 1

        try:
            retrieved = semantic_search.rank_chunks(query_embedding, chunks, TOP_K)
        except (ValueError, RuntimeError, TypeError) as error:
            eprint(f"Retrieval error for query '{entry['query_id']}' while ranking chunks: {error}")
            return 1

        result = evaluate_query(entry, retrieved, TOP_K)
        results.append(result)
        print_query_report(result, chunk_map, TOP_K)

    print_aggregate_report(results, TOP_K)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
