"""
Citation Graph Analysis
=======================
PageRank authority scoring and compliance gap analysis on the BIS cross-reference graph.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def compute_pagerank(
    graph: dict[int, list[int]],
    n_nodes: int,
    damping: float = 0.85,
    max_iter: int = 100,
) -> dict[int, float]:
    """Compute PageRank scores. Standards cited by many others score higher."""
    scores = np.ones(n_nodes) / n_nodes

    for _ in range(max_iter):
        new_scores = np.full(n_nodes, (1.0 - damping) / n_nodes)
        for node in range(n_nodes):
            neighbors = graph.get(node, [])
            if neighbors:
                share = damping * scores[node] / len(neighbors)
                for nb in neighbors:
                    if nb < n_nodes:
                        new_scores[nb] += share
        if np.abs(new_scores - scores).sum() < 1e-8:
            break
        scores = new_scores

    # Normalize to [0, 1]
    mn, mx = scores.min(), scores.max()
    if mx > mn:
        scores = (scores - mn) / (mx - mn)

    return {i: float(scores[i]) for i in range(n_nodes)}


def build_and_save_pagerank(graph: dict[int, list[int]], n_nodes: int, output_dir: Path):
    """Compute PageRank and save to disk."""
    pr = compute_pagerank(graph, n_nodes)
    with open(output_dir / "pagerank.json", "w") as f:
        json.dump(pr, f)
    print(f"  PageRank computed for {n_nodes} nodes")
    return pr


def get_compliance_gaps(
    primary_idxs: list[int],
    graph: dict[int, list[int]],
    standards: list[dict],
    pagerank: dict[int, float],
    max_results: int = 6,
) -> list[dict]:
    """
    2-hop graph expansion from primary results.
    Returns related standards sorted by PageRank authority.
    """
    visited = set(primary_idxs)
    candidates = []

    # 1-hop
    for idx in primary_idxs:
        for nb in graph.get(idx, []):
            if nb not in visited:
                visited.add(nb)
                candidates.append((nb, 1, pagerank.get(nb, 0.0)))

    # 2-hop
    hop1_nodes = [c[0] for c in candidates]
    for idx in hop1_nodes[:5]:
        for nb in graph.get(idx, []):
            if nb not in visited:
                visited.add(nb)
                candidates.append((nb, 2, pagerank.get(nb, 0.0)))

    # Sort by authority (PageRank), then by hop distance
    candidates.sort(key=lambda x: (-x[2], x[1]))

    results = []
    for idx, hop, pr_score in candidates[:max_results]:
        s = standards[idx]
        reason = "Directly referenced by primary standard" if hop == 1 else "Indirectly related (2-hop citation)"
        results.append({
            "standard_id": s["standard_id"],
            "title": s["title"],
            "category": s["category"],
            "scope": s.get("scope", "")[:200],
            "hop": hop,
            "authority": round(pr_score, 4),
            "reason": reason,
        })

    return results
