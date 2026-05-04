<p align="center">
  <img src="assets/logo.png" alt="ManakSetu Logo" width="160"/>
</p>

<h1 align="center">ManakSetu</h1>
<p align="center"><em>मानक + सेतु &nbsp;·&nbsp; Standard Bridge</em></p>

<p align="center">
  <b>AI-Powered BIS Standard Recommendation Engine for Micro & Small Enterprises</b><br/>
  <sub>BIS × SS Hackathon 2026 &nbsp;·&nbsp; AI / RAG Track &nbsp;·&nbsp; Team NineOneOne</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hit_Rate_%401-%20100%25-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/MRR_%405-1.0000-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Latency-~12ms-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Hallucinations-0%25-2D9B6B?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=flat-square"/>
  <img src="https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat-square"/>
</p>

---

## What is ManakSetu?

An MSE owner in India has to figure out which Bureau of Indian Standards (BIS) specification governs their product before they can apply for a license. The official SP 21 handbook has **561 standards across 8+ building material categories** — and navigating it manually takes 2–4 weeks and ₹10,000–20,000 in consultant fees.

ManakSetu fixes this. Type a plain-English description of your product. Get the right IS standard in **under 100ms**, with an AI-written explanation of *why* it applies and a step-by-step compliance checklist.

---

## Results

Tested on 10 real MSE queries spanning cement, bricks, steel, and sanitary ware.

| Metric | Score | Baseline Target |
|---|---|---|
| **Hit Rate @1** | **100%** | > 60% |
| **Hit Rate @3** | **100%** | > 80% |
| **MRR @5** | **1.0000** | > 0.70 |
| **Avg. Latency** | **~12 ms** | < 5000 ms |
| **Hallucinations** | **0%** | 0% |

Every query hit the correct standard at rank #1. MRR of 1.0 is the theoretical maximum.

---

## How it Works

```
User Query (plain English)
        │
        ▼
┌─────────────────────────────────┐
│  1. Intent Classification       │  standard_lookup | product_desc |
│     & Query Expansion           │  compliance | material_inquiry
│                                 │  → 4 targeted query variants
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  2. 3-Way Hybrid Retrieval      │  BM25Okapi  — exact term match
│     (per query variant)         │  TF-IDF     — bigram corpus match
│                                 │  FAISS Dense — semantic similarity
│                                 │  → up to 12 ranked candidate lists
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  3. Weighted RRF Fusion         │  score = Σ weight_i / (60 + rank_i)
│                                 │  weights shift by detected intent
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  4. PageRank Authority Boost    │  784-edge citation graph → ≤10%
│                                 │  multiplicative bonus for highly-
│                                 │  cited standards (IS 269, IS 456)
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  5. Citation Graph Expansion    │  2-hop neighborhood surfaces
│     + LLM Rationale (Groq)      │  compliance gaps + AI checklist
└─────────────────────────────────┘
        │
        ▼
   Top-5 Standards + Related Standards + AI Rationale + Checklist
```

### Key Design Decisions

**Standard-level chunking, not page-level.**
We parse SP 21 into 561 self-contained records — one per IS standard. Each record holds `standard_id`, `title`, `scope`, `category`, `references`, and `full_text`. Every retrieval hit is immediately actionable. No stitching page fragments, no lost context.

**Field weighting before indexing.**
Title is repeated 3× and scope 2× before BM25/TF-IDF indexing. The most informative fields get higher effective weight — no learned embeddings required.

**Adaptive intent weights.**
When a user types `IS 269`, BM25 weight = 2.5, Dense = 0.1. For `cement for marine environments`, weights shift toward Dense. This prevents exact-match queries from being polluted by semantic noise.

**PageRank on the citation graph.**
Standards that appear in many other standards' reference lists (IS 269, IS 456) earn a gentle authority bonus. Enough to break ties, not enough to dominate the ranking.

**Zero hallucination guarantee.**
Every `standard_id` in output comes from `data/standards.json`, parsed directly from the official PDF. The system never generates standard IDs — it only retrieves from a closed set.

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/manaksetu.git
cd manaksetu
pip install -r requirements.txt
```

### 2. Configure your Groq API key

```bash
cp .env.example .env
# Edit .env and add your key
# GROQ_API_KEY=gsk_...
```

> The AI rationale feature requires a free [Groq API key](https://console.groq.com). The retrieval engine works fully without it.

### 3. Build indexes (one-time)

The pre-built metadata files (`graph.json`, `pagerank.json`) are included. To rebuild everything from the PDF:

```bash
python build_indexes.py --pdf data/dataset.pdf
```

This creates `indexes/bm25_index.pkl`, `tfidf_matrix.npz`, `tfidf_vectorizer.pkl`, and `dense_index.faiss`.

### 4. Run inference (judge entry point)

```bash
python inference.py --input data/public_test_set.json --output results.json
```

### 5. Launch the full-stack dashboard

```bash
# Terminal 1 — Backend
python api.py

# Terminal 2 — Frontend (dev)
cd frontend && npm install && npm run dev
```

Or build and serve everything from FastAPI:

```bash
cd frontend && npm run build
python api.py   # → http://localhost:8000
```

---

## Project Structure

```
manaksetu/
├── api.py                   ← FastAPI backend (REST + static file server)
├── inference.py             ← Judge entry point (batch evaluation)
├── build_indexes.py         ← One-time index builder from PDF
├── eval_script.py           ← Hit Rate & MRR evaluation
├── requirements.txt
├── .env.example             ← Copy to .env and add your Groq key
│
├── src/
│   ├── ingest.py            ← PDF parser → 561 standard records
│   ├── retriever.py         ← BISRetriever — the full 5-stage pipeline
│   ├── dense_index.py       ← FAISS index builder (MiniLM-L6-v2)
│   ├── graph_analysis.py    ← PageRank + 2-hop citation expansion
│   └── llm_engine.py        ← Groq (Llama 3.1 8B) rationale generation
│
├── frontend/                ← Vite + React dashboard
│   └── src/App.jsx          ← Single-page app
│
├── data/
│   └── standards.json       ← 561 parsed IS standards (ground truth)
│
├── indexes/                 ← Pre-built metadata (large binaries git-ignored)
│   ├── graph.json           ← Citation adjacency list
│   ├── pagerank.json        ← Pre-computed authority scores
│   └── dense_model_name.txt
│
└── assets/
    └── logo.png
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Exact retrieval | BM25Okapi (`rank-bm25`) |
| Weighted retrieval | TF-IDF bigrams (`scikit-learn`) |
| Semantic retrieval | FAISS FlatIP + `all-MiniLM-L6-v2` |
| Fusion | Weighted Reciprocal Rank Fusion |
| Graph analysis | Custom PageRank (no networkx) |
| LLM | Groq API — Llama-3.1-8b-instant |
| Backend | FastAPI + Uvicorn |
| Frontend | Vite + React |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Optional | Enables AI rationale + compliance checklist generation |

---

## Team

**Team NineOneOne**

- Sanket Wathore
- Gudaru Pragathi

*BIS × SS Hackathon 2026 · AI / RAG Track*
