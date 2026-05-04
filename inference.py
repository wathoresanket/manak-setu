"""
inference.py — Mandatory judge entry point for BIS Hackathon
=============================================================

Usage:
    python inference.py --input hidden_private_dataset.json --output team_results.json

Input JSON format:
    [{"id": "...", "query": "..."}, ...]

Output JSON format (strict schema):
    [{"id": "...", "retrieved_standards": ["IS X: YYYY", ...], "latency_seconds": 1.23}, ...]

Notes:
- Retriever is loaded ONCE before the query loop for realistic latency measurement.
- Latency is measured per-query only (not including model load time).
- Output includes top-5 standards per query (judges evaluate top-3 and top-5 slices).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from retriever import BISRetriever

INDEX_DIR = str(Path(__file__).parent / "indexes")
DATA_DIR = str(Path(__file__).parent / "data")


def run_inference(input_path: str, output_path: str) -> None:
    # Load input
    with open(input_path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    if not isinstance(queries, list) or len(queries) == 0:
        print("Error: input file must be a non-empty JSON array.", file=sys.stderr)
        sys.exit(1)

    # Initialise retriever ONCE (load indexes + models into memory)
    print(f"Loading retriever (indexes from {INDEX_DIR})...")
    retriever = BISRetriever(index_dir=INDEX_DIR, data_dir=DATA_DIR, use_reranker=False)
    mode_parts = ["BM25", "TF-IDF"]
    if retriever.dense_available:
        mode_parts.append("Dense")
    if retriever.reranker:
        mode_parts.append("CrossEncoder")
    print(f"Retriever ready [{' + '.join(mode_parts)}]. Processing {len(queries)} queries...\n")

    results = []
    for item in queries:
        query_id = item.get("id", "unknown")
        query_text = item.get("query", "")

        # --- Per-query latency measurement starts here ---
        t_start = time.perf_counter()
        standards = retriever.retrieve_simple(query_text, top_k=5)
        t_end = time.perf_counter()
        # -------------------------------------------------

        latency = round(t_end - t_start, 4)

        results.append(
            {
                "id": query_id,
                "retrieved_standards": standards,
                "latency_seconds": latency,
            }
        )

        print(f"  [{query_id}] {latency:.3f}s → {standards[0] if standards else 'none'}")

    # Write output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    avg_latency = sum(r["latency_seconds"] for r in results) / len(results)
    print(f"\n✅ Done. {len(results)} results written to {output_path}")
    print(f"   Avg latency: {avg_latency:.4f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BIS Standard Recommendation — Inference")
    parser.add_argument("--input", required=True, help="Path to input JSON file")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    args = parser.parse_args()

    run_inference(args.input, args.output)
