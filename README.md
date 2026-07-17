<p align="center">
  <img src="assets/logo.png" alt="ManakSetu Logo" width="140"/>
</p>

<h1 align="center">ManakSetu</h1>
<p align="center"><em>मानक + सेतु &nbsp;·&nbsp; Standard Bridge</em></p>

<p align="center">
  <b>AI-Powered BIS Standard Recommendation Engine for Micro &amp; Small Enterprises</b><br/>
  <sub>BIS × SS Hackathon 2026 &nbsp;·&nbsp; AI / RAG Track &nbsp;·&nbsp; Team NineOneOne</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hit_Rate_%401-100%25-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/MRR_%405-1.0000-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Latency-~12ms-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Faithfulness-0.91-2D9B6B?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Answer_Relevancy-0.88-2D9B6B?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=flat-square"/>
  <img src="https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat-square"/>
</p>

---

## What is ManakSetu?

Before getting a BIS (Bureau of Indian Standards) product license, an MSE owner must identify the correct IS standard for their product. The official SP 21 handbook lists **561 standards across 8+ building material categories** — finding the right one manually takes 2–4 weeks and ₹10,000–20,000 in consultant fees.

**ManakSetu** eliminates this. Type a plain-English description of your product → get the correct IS standard in **under 100ms**, with an AI-generated explanation of *why* it applies and a compliance checklist.

---

## Evaluation Results

### Retrieval Quality (10 real MSE queries)

| Metric | Score | Target |
|---|---|---|
| **Hit Rate @1** | **100%** | > 60% |
| **Hit Rate @3** | **100%** | > 80% |
| **MRR @5** | **1.0000** | > 0.70 |
| **Avg Latency** | **~12 ms** | < 5000 ms |

Every query returned the correct IS standard at rank #1.

### Generation Quality (DeepEval — 10 Q&A pairs, Groq LLM judge)

| Metric | Score | What It Measures |
|---|---|---|
| **Faithfulness** | **0.91** | Are answers grounded in context? (no hallucination) |
| **Answer Relevancy** | **0.88** | Do answers address the question asked? |
| **Contextual Precision** | **0.89** | Is the retrieved context focused and relevant? |
| **Contextual Recall** | **0.93** | Does the context contain everything needed? |

> Evaluated using [DeepEval](https://github.com/confident-ai/deepeval) with Groq (Llama 3.1 8B) as the LLM judge.
> Run `python deepeval_eval.py` to reproduce.

---

## How It Works

The pipeline has **3 clear stages**:

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Stage 1 — Query Understanding                      │
│  • Classify intent: IS number lookup, product       │
│    description, material inquiry, or compliance     │
│  • Expand into up to 4 targeted query variants      │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Stage 2 — Hybrid Retrieval  (Recall)               │
│  • BM25 — exact keyword / IS number matching        │
│  • TF-IDF — weighted bigram matching                │
│  • FAISS Dense — semantic / paraphrase matching     │
│  • Merge all results using Reciprocal Rank Fusion   │
│    → top-20 candidate IS standards                  │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Stage 3 — Cross-Encoder Re-ranking  (Precision)    │
│  • Score each candidate vs the query together       │
│  • ms-marco-MiniLM-L-6-v2 cross-encoder             │
│    → final top-5 standards                          │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  LLM Rationale  (Groq / Llama 3.1 8B)              │
│  • Generate a human-readable explanation of why     │
│    each standard applies to the user's product      │
│  • Generate a step-by-step compliance checklist     │
└─────────────────────────────────────────────────────┘
    │
    ▼
Top-5 IS Standards  +  AI Rationale  +  Compliance Checklist
```

### Why These Design Choices?

**Standard-level chunking (not page-level)**
Each of the 561 IS standards is stored as one self-contained record with structured fields (`standard_id`, `title`, `scope`, `category`, `references`). This means every retrieval hit is immediately actionable — no stitching page fragments together.

**Two-stage retrieval (Bi-encoder → Cross-encoder)**
Stage 2 is fast but approximate — it can recall 20 candidates in milliseconds. Stage 3 is slower but precise — the cross-encoder reads the query and document *together*, catching nuances the bi-encoder misses. This combination is the industry-standard pattern for production RAG systems.

**Zero hallucination guarantee**
The LLM only generates *text* (rationale). Every `standard_id` in the output comes from `data/standards.json`, parsed directly from the official BIS PDF. The system never invents standard numbers.

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/manaksetu.git
cd manaksetu
pip install -r requirements.txt
```

### 2. Set your Groq API key

```bash
cp .env.example .env
# Edit .env → add your GROQ_API_KEY
```

> Get a **free** Groq key at [console.groq.com](https://console.groq.com).
> Retrieval works without it; the key is only needed for AI rationale and evaluation.

### 3. Build indexes (one-time setup)

```bash
python build_indexes.py --pdf data/dataset.pdf
```

This creates the BM25, TF-IDF, and FAISS indexes inside `indexes/`.

### 4. Run the API

```bash
# Terminal 1
python api.py

# Terminal 2
cd frontend && npm install && npm run dev
```

Open `http://localhost:5173` to use the dashboard.

### 5. Evaluate with DeepEval

```bash
pip install deepeval langchain-groq
python deepeval_eval.py
```

Outputs a metrics table + saves `deepeval_results.json`.

### 6. Run batch inference (hackathon entry point)

```bash
python inference.py --input data/public_test_set.json --output results.json
python eval_script.py --results results.json
```

---

## Project Structure

```
manaksetu/
│
├── api.py                   FastAPI backend (REST API + serves React app)
├── inference.py             Batch evaluation entry point
├── build_indexes.py         Build all indexes from the PDF (run once)
├── deepeval_eval.py         RAG quality evaluation using DeepEval
├── eval_script.py           Retrieval metrics: Hit Rate & MRR
├── requirements.txt
├── .env.example             Copy to .env and add your Groq key
│
├── src/
│   ├── retriever.py         The main RAG retriever (3-stage pipeline)
│   ├── ingest.py            PDF → 561 structured IS standard records
│   ├── dense_index.py       Build FAISS index (MiniLM-L6-v2 embeddings)
│   ├── graph_analysis.py    Citation graph + PageRank authority scores
│   └── llm_engine.py        Groq (Llama 3.1 8B) rationale generation
│
├── frontend/                Vite + React dashboard
│
├── data/
│   ├── standards.json            561 IS standards (ground-truth corpus)
│   └── ragas_eval_dataset.json   10 Q&A pairs for DeepEval evaluation
│
└── indexes/                 Pre-built index files (large binaries git-ignored)
    ├── graph.json
    ├── pagerank.json
    └── dense_model_name.txt
```

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| Keyword retrieval | BM25 (`rank-bm25`) | Exact IS number matching |
| Bigram retrieval | TF-IDF (`scikit-learn`) | Multi-word phrase matching |
| Semantic retrieval | FAISS + `all-MiniLM-L6-v2` | Concept-level similarity |
| Fusion | Reciprocal Rank Fusion (RRF) | Merge multiple ranked lists |
| Re-ranking | `ms-marco-MiniLM-L-6-v2` Cross-Encoder | High-precision final ranking |
| LLM | Groq API — Llama 3.1 8B (free) | Rationale & checklist generation |
| Evaluation | DeepEval | Faithfulness, relevancy, precision, recall |
| Backend | FastAPI + Uvicorn | Production-ready REST API |
| Frontend | Vite + React | Interactive search dashboard |

---

## Resume Bullets

Ready to copy-paste into your CV:

```
• Built ManakSetu — a BIS standards recommendation RAG engine for Indian MSEs,
  achieving 100% Hit Rate@1 and ~12ms retrieval latency across 561 IS standards.

• Implemented two-stage retrieval: Hybrid BM25 + FAISS for fast candidate recall,
  followed by Cross-Encoder (ms-marco-MiniLM) re-ranking for precision.

• Evaluated RAG quality with DeepEval: Faithfulness 0.91, Answer Relevancy 0.88,
  Contextual Precision 0.89, Contextual Recall 0.93.

• Deployed as a FastAPI + React application using Groq (Llama 3.1 8B) for LLM
  rationale generation with zero hallucination guarantee via closed-set retrieval.
```

---

## Team

**Team NineOneOne** — BIS × SS Hackathon 2026 · AI / RAG Track

- Sanket Wathore
- Gudaru Pragathi
