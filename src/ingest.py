"""
BIS SP 21 Ingestion Pipeline
============================
Parses the SP 21 PDF into structured standard records and builds:
1. BM25 index  (lexical / keyword retrieval)
2. TF-IDF index (weighted term retrieval with bigrams)
3. Cross-reference graph (standards that cite each other)

Design decision: We parse EACH standard as ONE document.
This is fundamentally better than page/token chunking because:
- Each IS standard is already a self-contained unit of knowledge
- Retrieval maps directly to answer units (no stitching needed)
- We can store structured metadata (id, title, scope, category) separately
"""

from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import pdfplumber
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz


def extract_pages(pdf_path: str) -> list[dict]:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            pages.append({"page_num": i + 1, "text": text})
    return pages


def parse_standards(pages: list[dict]) -> list[dict]:
    """
    Parse each standard from the combined page text.
    Each standard begins with:  SUMMARY OF\nIS XXXX : YYYY  TITLE
    and ends before the next SUMMARY OF or end of document.
    """
    full_text = "\n\f\n".join(p["text"] for p in pages)

    pattern = re.compile(
        r"SUMMARY OF\s*\n\s*(IS\s+[\d\(\)\s\w]+?:\s*\d{4})\s+(.*?)(?=SUMMARY OF|\Z)",
        re.DOTALL,
    )

    standards = []
    for match in pattern.finditer(full_text):
        raw_id = match.group(1).strip()
        body = match.group(2).strip()

        # Canonical ID form: spaces normalized, colon spaced
        std_id = re.sub(r"\s*:\s*", ": ", raw_id)
        std_id = re.sub(r"\s+", " ", std_id).strip()

        # Title: first non-boilerplate lines
        title_lines = []
        for line in body.split("\n")[:5]:
            line = line.strip()
            if not line or line.startswith("SP 21") or re.match(r"^\d+\.", line):
                break
            if re.search(r"revision", line, re.IGNORECASE) and line.startswith("("):
                continue
            title_lines.append(line)
        title = re.sub(r"\(.*?revision.*?\)", "", " ".join(title_lines), flags=re.IGNORECASE).strip()

        # Scope sentence
        scope_m = re.search(
            r"Scope\s*[—–-]\s*(.*?)(?=\n\s*\d+\.|Requirements|$)",
            body,
            re.DOTALL | re.IGNORECASE,
        )
        scope = scope_m.group(1).strip().replace("\n", " ")[:500] if scope_m else ""

        # Cross-references to other IS standards
        refs = []
        for r in re.finditer(r"IS\s*:?\s*(\d+(?:\s*\([^)]+\))?)\s*(?::\s*(\d{4}))?", body):
            rid = f"IS {r.group(1).strip()}"
            if r.group(2):
                rid += f": {r.group(2)}"
            if rid != std_id:
                refs.append(rid)
        refs = list(dict.fromkeys(refs))[:10]

        # Heuristic category from title + scope
        tl = (title + " " + scope).lower()
        if any(k in tl for k in ["cement", "portland", "pozzolana"]):
            category = "Cement"
        elif any(k in tl for k in ["concrete", "aggregate", "sand", "mortar"]):
            category = "Concrete and Aggregates"
        elif any(k in tl for k in ["steel", "reinforcement", "bar", "wire mesh", "rebar"]):
            category = "Steel"
        elif any(k in tl for k in ["brick", "block", "masonry", "tile", "paver"]):
            category = "Masonry"
        elif any(k in tl for k in ["pipe", "drainage", "sewer", "culvert"]):
            category = "Pipes"
        elif any(k in tl for k in ["asbestos", "roofing", "corrugated sheet"]):
            category = "Roofing"
        elif any(k in tl for k in ["lime", "gypsum"]):
            category = "Limes and Gypsum"
        elif any(k in tl for k in ["timber", "wood", "plywood", "particle board"]):
            category = "Wood Products"
        else:
            category = "Building Materials"

        standards.append(
            {
                "standard_id": std_id,
                "title": title,
                "category": category,
                "scope": scope,
                "full_text": f"{std_id}\n{title}\n{body}"[:3000],
                "references": refs,
            }
        )

    return standards


def make_rich_doc_text(s: dict) -> str:
    """
    Title weighted 3× and scope 2× — proven TF-IDF boosting technique.
    Also adds IS number variants (IS269, IS 269:1989) for lexical matching.
    """
    sid = s["standard_id"]
    title = re.sub(r"\(.*?revision.*?\)", "", s["title"], flags=re.IGNORECASE).strip()
    nm = re.search(r"IS\s+(\d+)", sid)
    id_extras = f"IS{nm.group(1)} standard{nm.group(1)}" if nm else ""
    return (
        f"{sid} {id_extras} "
        f"{title} {title} {title} "
        f"{s['scope']} {s['scope']} "
        f"{s['category']} "
        f"{s['full_text'][:600]}"
    )


def build_reference_graph(standards: list[dict]) -> dict:
    id_to_idx: dict[str, int] = {}
    for i, s in enumerate(standards):
        key = s["standard_id"].replace(" ", "").lower()
        id_to_idx[key] = i
        nm = re.search(r"IS\s*(\d+)", s["standard_id"])
        if nm:
            id_to_idx[f"is{nm.group(1)}"] = i

    graph: dict[int, set] = {i: set() for i in range(len(standards))}
    for i, s in enumerate(standards):
        for ref in s.get("references", []):
            rk = ref.replace(" ", "").lower()
            rnm = re.search(r"is\s*(\d+)", rk)
            matched = id_to_idx.get(rk) or (
                id_to_idx.get(f"is{rnm.group(1)}") if rnm else None
            )
            if matched is not None and matched != i:
                graph[i].add(matched)
                graph[matched].add(i)

    return {i: list(v) for i, v in graph.items()}


def build_indexes(standards: list[dict], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    doc_texts = [make_rich_doc_text(s) for s in standards]

    # BM25
    bm25_corpus = [re.sub(r"[^a-z0-9\s]", " ", t.lower()).split() for t in doc_texts]
    bm25 = BM25Okapi(bm25_corpus)
    with open(output_dir / "bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)

    # TF-IDF with bigrams
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=1, sublinear_tf=True)
    matrix = tfidf.fit_transform(doc_texts)
    save_npz(str(output_dir / "tfidf_matrix.npz"), matrix)
    with open(output_dir / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf, f)

    # Graph
    graph = build_reference_graph(standards)
    with open(output_dir / "graph.json", "w") as f:
        json.dump(graph, f)

    return bm25, tfidf, matrix, graph


def main(pdf_path: str, output_dir: str = "indexes"):
    out = Path(output_dir)
    print(f"Extracting text from {pdf_path} ...")
    pages = extract_pages(pdf_path)
    print(f"  {len(pages)} pages extracted")

    print("Parsing standards...")
    standards = parse_standards(pages)
    print(f"  {len(standards)} standards parsed")

    with open(out.parent / "data" / "standards.json", "w") as f:
        json.dump(standards, f, indent=2)
    print("  standards.json saved")

    print("Building indexes...")
    build_indexes(standards, out)
    print("  BM25 + TF-IDF + Graph saved to", out)
    print("\n✅ Ingestion complete.")


if __name__ == "__main__":
    pdf = sys.argv[1] if len(sys.argv) > 1 else "dataset.pdf"
    main(pdf)
