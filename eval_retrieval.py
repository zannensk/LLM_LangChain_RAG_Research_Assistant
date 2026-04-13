"""
Lightweight retrieval evaluation harness (Recall@K).
"""

import argparse
import json
from pathlib import Path

from llm_langchain_rag_ra_groq import CONFIG, collection, embeddings, search_research_db


def load_queries(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            items.append(record)
    return items


def recall_at_k(results, expected_titles):
    if not expected_titles:
        return 0.0
    normalized_expected = {t.lower() for t in expected_titles}
    hits = 0
    for res in results:
        title = res.get("title", "").lower()
        if title in normalized_expected:
            hits += 1
    return hits / len(normalized_expected)


def run_eval(query_file: Path, k: int):
    queries = load_queries(query_file)
    if not queries:
        print("No queries found; exiting.")
        return

    scores = []
    for item in queries:
        query = item["query"]
        expected = item.get("relevant_titles", [])
        results = search_research_db(query, collection, embeddings, top_k=k)
        score = recall_at_k(results, expected)
        scores.append(score)
        print(f"Query: {query}")
        print(f"  Recall@{k}: {score:.2f} | expected: {expected}")

    avg = sum(scores) / len(scores)
    print("\n---")
    print(f"Average Recall@{k}: {avg:.2f} over {len(scores)} queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval performance (Recall@K).")
    parser.add_argument("--k", type=int, default=CONFIG.top_k_retrieval, help="Number of docs to retrieve.")
    parser.add_argument("--queries", type=Path, default=Path("eval/sample_eval.jsonl"), help="Path to JSONL queries.")
    args = parser.parse_args()

    run_eval(args.queries, args.k)

