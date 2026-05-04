"""
Dense Embedding Index Builder
=============================
Builds a FAISS index from sentence-transformer embeddings for semantic retrieval.
Uses all-MiniLM-L6-v2 (384-dim, fast, CPU-friendly).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"


def _make_dense_text(s: dict) -> str:
    """Natural-language representation for dense encoding (different from BM25 keyword-heavy text)."""
    parts = [s["standard_id"], s["title"]]
    if s.get("scope"):
        parts.append(s["scope"][:300])
    if s.get("category"):
        parts.append(f"Category: {s['category']}")
    return " ".join(parts)


def build_dense_index(standards: list[dict], output_dir: Path, model_name: str = MODEL_NAME):
    """Encode all standards and build a FAISS FlatIP index."""
    import faiss
    from sentence_transformers import SentenceTransformer

    print(f"  Loading dense model: {model_name}")
    model = SentenceTransformer(model_name)

    texts = [_make_dense_text(s) for s in standards]
    print(f"  Encoding {len(texts)} standards ...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True, batch_size=64)
    embeddings = embeddings.astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine sim with normalized vecs
    index.add(embeddings)

    out = output_dir / "dense_index.faiss"
    faiss.write_index(index, str(out))

    with open(output_dir / "dense_model_name.txt", "w") as f:
        f.write(model_name)

    print(f"  Dense index saved ({dim}-dim, {index.ntotal} vectors)")
    return index
