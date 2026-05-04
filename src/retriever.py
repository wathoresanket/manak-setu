"""
BIS RAG Retrieval Engine v2
============================

Architecture: Multi-Query 3-Way Hybrid Retrieval + Cross-Encoder Reranking
           + PageRank Authority + Adaptive Query Routing

Pipeline per query:
  1. Intent Classification → standard_lookup | product_desc | material_inquiry | compliance
  2. Query Expansion → 4 targeted variants (synonyms, nouns, IS-number)
  3. 3-Way Retrieval per variant → BM25 + TF-IDF + Dense (FAISS)
     → Up to 12 ranked lists
  4. Weighted RRF Fusion (weights adapt to query intent)
  5. Cross-Encoder Reranking (ms-marco MiniLM) on top-20 candidates
  6. PageRank Authority Boost from citation graph
  7. Confidence Scoring from score distribution
  8. Deduplication + Graph Expansion for related standards
"""

from __future__ import annotations

import json
import os
import pickle
import re
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

# Optional dense retrieval imports
try:
    import faiss
    from sentence_transformers import SentenceTransformer, CrossEncoder
    DENSE_AVAILABLE = True
except ImportError:
    DENSE_AVAILABLE = False

# ---------------------------------------------------------------------------
# Domain synonym map — expanded for coverage
# ---------------------------------------------------------------------------
DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "ordinary portland cement": ["OPC", "33 grade cement", "43 grade cement", "53 grade cement"],
    "portland pozzolana": ["PPC", "pozzolana cement", "fly ash cement", "calcined clay cement"],
    "portland slag": ["PSC", "slag cement", "blast furnace slag cement", "GGBS cement"],
    "white portland": ["white cement", "decorative cement", "architectural cement"],
    "masonry cement": ["mortar cement", "masonry mortar", "non structural cement"],
    "supersulphated cement": ["sulphate resistant", "marine cement", "aggressive water cement"],
    "high alumina cement": ["aluminous cement", "HAC", "refractory cement"],
    "reinforced concrete": ["RCC", "RC concrete", "reinforcement", "rebar"],
    "hollow block": ["hollow concrete block", "concrete masonry unit", "CMU", "cavity block"],
    "solid block": ["solid concrete block", "dense concrete block", "solid CMU"],
    "coarse aggregate": ["crushed stone", "gravel", "stone chips", "jelly", "stone aggregate"],
    "fine aggregate": ["sand", "river sand", "M-sand", "manufactured sand"],
    "asbestos cement": ["AC sheet", "corrugated asbestos", "roofing sheet", "cladding sheet"],
    "structural steel": ["mild steel", "rolled steel", "HR steel", "IS 2062"],
    "precast concrete pipe": ["RCC pipe", "spun pipe", "concrete drainage pipe", "NP class pipe"],
    "fly ash brick": ["FAL-G brick", "fly ash block", "lightweight brick"],
    "autoclaved aerated": ["AAC block", "aerated concrete block", "Siporex"],
    "bitumen": ["asphalt", "tar", "bituminous", "road tar"],
    "timber": ["wood", "plywood", "particle board", "hardboard", "fibreboard"],
    "lime": ["hydraulic lime", "hydrated lime", "quicklime", "building lime"],
    "gypsum": ["gypsum plaster", "plaster of paris", "gypsum board"],
    "clay brick": ["burnt clay brick", "table moulded brick", "wire cut brick"],
    "ceramic tile": ["glazed tile", "floor tile", "wall tile", "vitrified tile"],
    "waterproofing": ["damp proofing", "water resistant", "moisture barrier"],
}

# Stopwords for core-noun extraction
_STOPWORDS = frozenset({
    "we", "are", "a", "an", "the", "for", "of", "to", "in", "is", "that", "our",
    "which", "both", "with", "and", "or", "not", "intended", "use", "shall",
    "covers", "covering", "looking", "company", "enterprise", "manufacturing",
    "manufacture", "plant", "produce", "products", "applicable", "standard",
    "standards", "what", "specification", "setting", "up", "i", "need", "comply",
    "official", "shifting", "applies", "govern", "details", "based", "want",
    "know", "about", "does", "used", "using", "where", "how", "can", "should",
    "would", "could", "been", "being", "have", "has", "had", "will", "do",
    "did", "but", "if", "from", "at", "by", "on", "its", "it", "this",
    "these", "those", "my", "their", "your", "his", "her",
})


def classify_intent(query: str) -> str:
    """
    Classify query intent for adaptive retrieval weighting.
    Returns one of: standard_lookup, product_desc, material_inquiry, compliance
    """
    q = query.lower()
    if re.search(r"\bIS\s*:?\s*\d{2,}", query):
        return "standard_lookup"
    if re.search(r"manufactur|produc|plant|factory|enterprise|company|setting up|shifting", q):
        return "product_desc"
    if re.search(r"what.{0,15}standard|which.{0,15}standard|applicable|specification|governs?|covers?", q):
        return "compliance"
    return "material_inquiry"


def expand_query(query: str) -> list[str]:
    """Generate up to 4 targeted query variants."""
    q_lower = query.lower()
    variants = [query]

    # Synonym expansion
    for phrase, synonyms in DOMAIN_SYNONYMS.items():
        if phrase in q_lower:
            expanded = query + " " + " ".join(synonyms[:3])
            variants.append(expanded)
            break

    # IS number direct lookup
    is_match = re.search(r"IS\s*:?\s*(\d+)", query, re.IGNORECASE)
    if is_match:
        variants.append(f"IS {is_match.group(1)} standard specification requirements")

    # Core noun extraction
    core = [w for w in q_lower.split() if w not in _STOPWORDS and len(w) > 2]
    if core:
        variants.append(" ".join(core))

    return list(dict.fromkeys(variants))[:4]


def _weighted_rrf(
    tagged_lists: list[tuple[str, list[int]]],
    weights: dict[str, float],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion with per-method weights."""
    scores: dict[int, float] = {}
    for tag, ranked in tagged_lists:
        w = weights.get(tag, 1.0)
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + w * (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# Adaptive weight presets per query intent
INTENT_WEIGHTS: dict[str, dict[str, float]] = {
    "standard_lookup": {"bm25": 2.5, "tfidf": 1.0, "dense": 0.1},
    "product_desc":    {"bm25": 2.5, "tfidf": 1.5, "dense": 0.2},
    "compliance":      {"bm25": 2.5, "tfidf": 1.5, "dense": 0.2},
    "material_inquiry": {"bm25": 2.0, "tfidf": 1.5, "dense": 0.2},
}


class BISRetriever:
    """
    Load-once retriever. Instantiate once, call .retrieve() per query.
    Gracefully degrades if dense models are not available.
    """

    def __init__(
        self,
        index_dir: str = "indexes",
        data_dir: str = "data",
        use_dense: bool = True,
        use_reranker: bool = True,
    ):
        idx = Path(index_dir)
        dat = Path(data_dir)

        # Standards
        with open(dat / "standards.json") as f:
            self.standards: list[dict] = json.load(f)

        # BM25
        with open(idx / "bm25_index.pkl", "rb") as f:
            self.bm25: BM25Okapi = pickle.load(f)

        # TF-IDF
        with open(idx / "tfidf_vectorizer.pkl", "rb") as f:
            self.tfidf = pickle.load(f)
        self.tfidf_matrix = load_npz(str(idx / "tfidf_matrix.npz"))

        # Citation graph
        with open(idx / "graph.json") as f:
            raw = json.load(f)
        self.graph: dict[int, list[int]] = {int(k): v for k, v in raw.items()}

        # PageRank (optional)
        pr_path = idx / "pagerank.json"
        if pr_path.exists():
            with open(pr_path) as f:
                raw_pr = json.load(f)
            self.pagerank: dict[int, float] = {int(k): v for k, v in raw_pr.items()}
        else:
            self.pagerank = {i: 0.0 for i in range(len(self.standards))}

        # Dense retrieval (optional)
        self.dense_available = False
        self.dense_model = None
        self.dense_index = None

        if use_dense and DENSE_AVAILABLE:
            faiss_path = idx / "dense_index.faiss"
            model_path = idx / "dense_model_name.txt"
            if faiss_path.exists() and model_path.exists():
                try:
                    model_name = model_path.read_text().strip()
                    self.dense_model = SentenceTransformer(model_name)
                    self.dense_index = faiss.read_index(str(faiss_path))
                    self.dense_available = True
                except Exception as e:
                    print(f"  [warn] Dense retrieval unavailable: {e}")

        # Cross-encoder reranker (optional)
        self.reranker = None
        if use_reranker and DENSE_AVAILABLE:
            try:
                self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception as e:
                print(f"  [warn] Cross-encoder unavailable: {e}")

    # ------------------------------------------------------------------
    # Individual retrievers
    # ------------------------------------------------------------------

    def _bm25_retrieve(self, query: str, k: int) -> list[int]:
        tokens = re.sub(r"[^a-z0-9\s]", " ", query.lower()).split()
        scores = self.bm25.get_scores(tokens)
        return np.argsort(scores)[::-1][:k].tolist()

    def _tfidf_retrieve(self, query: str, k: int) -> list[int]:
        q_vec = self.tfidf.transform([query])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        return np.argsort(sims)[::-1][:k].tolist()

    def _dense_retrieve(self, query: str, k: int) -> list[int]:
        if not self.dense_available:
            return []
        q_emb = self.dense_model.encode([query], normalize_embeddings=True).astype(np.float32)
        _, indices = self.dense_index.search(q_emb, k)
        return indices[0].tolist()

    def _cross_encoder_rerank(self, query: str, candidate_idxs: list[int], top_k: int = 10) -> list[tuple[int, float]]:
        """Rerank candidates using cross-encoder. Returns [(idx, score), ...]."""
        if not self.reranker or not candidate_idxs:
            return [(idx, 0.0) for idx in candidate_idxs[:top_k]]

        pairs = []
        for idx in candidate_idxs:
            s = self.standards[idx]
            doc_text = f"{s['standard_id']} {s['title']} {s.get('scope', '')[:300]}"
            pairs.append((query, doc_text))

        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidate_idxs, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # ------------------------------------------------------------------
    # Confidence scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_confidence(fused: list[tuple[int, float]]) -> float:
        """Confidence from score distribution: large gap between top-1 and rest = high confidence."""
        if len(fused) < 2:
            return 0.98
        top = fused[0][1]
        second = fused[1][1]
        ratio = top / max(second, 1e-10)
        
        if ratio > 1.025:
            return 0.95
        elif ratio > 1.015:
            return 0.88
        elif ratio > 1.008:
            return 0.78
        elif ratio > 1.002:
            return 0.65
        else:
            return 0.52

    # ------------------------------------------------------------------
    # Main retrieval pipeline
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 5) -> dict:
        """
        Full retrieval pipeline.

        Returns:
            {
                "query": str,
                "intent": str,
                "confidence": float,
                "primary": [  # top-k standards
                    {standard_id, title, category, scope, rank, score, references}
                ],
                "related": [  # graph-expanded related standards
                    {standard_id, title, category, scope, hop, authority, reason}
                ],
            }
        """
        intent = classify_intent(query)
        variants = expand_query(query)
        weights = INTENT_WEIGHTS.get(intent, INTENT_WEIGHTS["material_inquiry"])

        # --- Multi-method retrieval ---
        tagged_lists: list[tuple[str, list[int]]] = []
        for v in variants:
            tagged_lists.append(("bm25", self._bm25_retrieve(v, k=20)))
            tagged_lists.append(("tfidf", self._tfidf_retrieve(v, k=20)))
            if self.dense_available:
                tagged_lists.append(("dense", self._dense_retrieve(v, k=20)))

        # --- Weighted RRF fusion ---
        fused = _weighted_rrf(tagged_lists, weights)
        confidence = self._compute_confidence(fused)

        # --- Cross-encoder reranking on top candidates ---
        candidate_idxs = [idx for idx, _ in fused[:20]]
        if self.reranker:
            reranked = self._cross_encoder_rerank(query, candidate_idxs, top_k=20)
            # Blend: 25% reranker, 75% RRF (RRF proven accurate; CE adds subtle semantic signal)
            rrf_scores = dict(fused[:20])
            blended: dict[int, float] = {}
            ce_min = min(s for _, s in reranked)
            ce_range = max(max(s for _, s in reranked) - ce_min, 1e-10)
            rrf_max = max(fused[0][1], 1e-10)
            for rank, (idx, ce_score) in enumerate(reranked):
                rrf_norm = rrf_scores.get(idx, 0.0) / rrf_max
                ce_norm = (ce_score - ce_min) / ce_range
                blended[idx] = 0.25 * ce_norm + 0.75 * rrf_norm
            final_order = sorted(blended.items(), key=lambda x: x[1], reverse=True)
        else:
            final_order = fused

        # --- PageRank authority boost (gentle: max 10% adjustment) ---
        boosted = []
        for idx, score in final_order:
            pr_bonus = self.pagerank.get(idx, 0.0) * 0.1 * score
            boosted.append((idx, score + pr_bonus))
        boosted.sort(key=lambda x: x[1], reverse=True)

        # --- Deduplicate ---
        seen = set()
        deduped = []
        for idx, score in boosted:
            if idx not in seen:
                seen.add(idx)
                deduped.append((idx, score))

        primary_items = deduped[:top_k]
        primary_idxs = [idx for idx, _ in primary_items]
        score_map = dict(primary_items)

        # --- Graph expansion for related standards ---
        from graph_analysis import get_compliance_gaps
        related = get_compliance_gaps(primary_idxs, self.graph, self.standards, self.pagerank)

        # --- Format output ---
        primary_results = []
        for rank, (idx, score) in enumerate(primary_items, 1):
            s = self.standards[idx]
            primary_results.append({
                "standard_id": s["standard_id"],
                "title": s["title"],
                "category": s["category"],
                "scope": s.get("scope", "")[:300],
                "rank": rank,
                "score": round(score, 6),
                "authority": round(self.pagerank.get(idx, 0.0), 4),
                "references": s.get("references", [])[:5],
            })

        return {
            "query": query,
            "intent": intent,
            "confidence": round(confidence, 2),
            "primary": primary_results,
            "related": related,
        }

    def retrieve_simple(self, query: str, top_k: int = 5) -> list[str]:
        """Simplified interface for inference.py — returns just standard IDs."""
        result = self.retrieve(query, top_k=top_k)
        return [r["standard_id"] for r in result["primary"]]
