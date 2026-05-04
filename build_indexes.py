"""
build_indexes.py — Run ONCE to create all retrieval indexes from the PDF.
Now builds: BM25 + TF-IDF + Dense (FAISS) + Citation Graph + PageRank

Usage:
    python build_indexes.py --pdf data/dataset.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ingest import extract_pages, parse_standards, build_indexes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to SP 21 dataset PDF")
    parser.add_argument("--index-dir", default="indexes", help="Output dir for indexes")
    parser.add_argument("--data-dir", default="data", help="Output dir for data files")
    parser.add_argument("--skip-dense", action="store_true", help="Skip dense index build")
    args = parser.parse_args()

    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    idx_dir = Path(args.index_dir)
    idx_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract text
    print(f"📄 Extracting pages from {args.pdf}...")
    pages = extract_pages(args.pdf)
    print(f"   {len(pages)} pages extracted")

    # 2. Parse standards
    print("🔍 Parsing standards...")
    standards = parse_standards(pages)
    print(f"   {len(standards)} standards parsed")

    standards_path = Path(args.data_dir) / "standards.json"
    with open(standards_path, "w") as f:
        json.dump(standards, f, indent=2)
    print(f"   Saved to {standards_path}")

    # 3. Build BM25 + TF-IDF + Graph
    print("🏗️  Building BM25 + TF-IDF indexes...")
    bm25, tfidf, matrix, graph = build_indexes(standards, idx_dir)

    # 4. Build PageRank from citation graph
    print("📊 Computing PageRank authority scores...")
    from graph_analysis import build_and_save_pagerank
    build_and_save_pagerank(
        {int(k): v for k, v in graph.items()},
        len(standards),
        idx_dir,
    )

    # 5. Build Dense (FAISS) index
    if not args.skip_dense:
        print("🧠 Building dense embedding index...")
        try:
            from dense_index import build_dense_index
            build_dense_index(standards, idx_dir)
        except ImportError:
            print("   [skip] sentence-transformers/faiss not installed")
        except Exception as e:
            print(f"   [skip] Dense index failed: {e}")
    else:
        print("   [skip] Dense index (--skip-dense)")

    print(f"\n✅ All done!")
    print(f"   Standards : {standards_path}")
    print(f"   Indexes   : {args.index_dir}/")
    print(f"\nNext: python inference.py --input data/public_test_set.json --output results.json")


if __name__ == "__main__":
    main()
