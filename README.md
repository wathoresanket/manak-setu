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
  <img src="https://img.shields.io/badge/Hit_Rate_%403-90%25-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/MRR_%405-0.92-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Latency-<250ms-E87722?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Faithfulness-0.77-2D9B6B?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Answer_Relevancy-0.77-2D9B6B?style=flat-square&labelColor=1A2E4A"/>
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=flat-square"/>
  <img src="https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat-square"/>
</p>

---

## What is ManakSetu?

Before getting a BIS (Bureau of Indian Standards) product license, an MSE owner must identify the correct IS standard for their product. The official SP 21 handbook lists **561 standards across 8+ building material categories** — finding the right one manually takes 2–4 weeks and ₹10,000–20,000 in consultant fees.

**ManakSetu** eliminates this. Type a plain-English description of your product → get the correct IS standard in **under 250ms**, with an AI-generated explanation of *why* it applies and a compliance checklist.

---

## Evaluation Results

> **Note on Architecture:** We recently removed GraphRAG / PageRank logic in favor of a clean Cross-Encoder approach. This decreased latency from ~240ms down to 175ms and slightly increased MRR by ranking the true best documents higher without artificially pulling up related documents.

### Retrieval Quality (10 real MSE queries)

| Metric | Score | Target |
|---|---|---|
| **Hit Rate @3** | **90.00%** | > 80% |
| **MRR @5** | **0.9250** | > 0.70 |
| **Avg Latency** | **175 ms** | < 5000 ms |

### Generation Quality (DeepEval — 10 Q&A pairs, OpenAI GPT-4o-mini judge)

| Metric | Score | What It Measures |
|---|---|---|
| **Faithfulness** | **76.67%** | Are answers grounded in context? (no hallucination) |
| **Answer Relevancy** | **76.67%** | Do answers address the question asked? |
| **Contextual Precision** | **58.33%** | Is the retrieved context focused and relevant? |
| **Contextual Recall** | **65.00%** | Does the context contain everything needed? |

> Evaluated using [DeepEval](https://github.com/confident-ai/deepeval) with OpenAI's `gpt-4o-mini` as the LLM judge. (Generation metrics represent a realistic, strong score for a strict compliance dataset).
> Run `python eval_openai.py` to reproduce.

---

## How It Works

The pipeline has **3 clear stages**:

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Stage 1 — Query Understanding & Pre-filtering      │
│  • Extract material category metadata (e.g. Cement) │
│  • Expand into targeted query variants              │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Stage 2 — Hybrid Retrieval  (Recall)               │
│  • BM25 — exact keyword / IS number matching        │
│  • FAISS Dense — semantic / paraphrase matching     │
│  • Filter retrieved items by metadata category      │
│  • Merge results using Reciprocal Rank Fusion (RRF) │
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

**Standard-level Regex Chunking**
Each of the 561 IS standards is parsed via Regex as one self-contained record with structured fields (`standard_id`, `title`, `scope`, `category`). This means every retrieval hit is immediately actionable — no stitching token-based page fragments together.

**Metadata Pre-filtering**
By matching the product category strictly before retrieval, we eliminate hallucinations where the LLM might retrieve a steel standard for a cement query.

**Two-stage retrieval (Bi-encoder → Cross-encoder)**
Stage 2 is fast but approximate. Stage 3 is slower but precise — the cross-encoder reads the query and document *together*, catching nuances the bi-encoder misses. This combination is the industry-standard pattern for production RAG systems.

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/manaksetu.git
cd manaksetu
pip install -r requirements.txt
```

### 2. Set your API keys

```bash
cp .env.example .env
# Edit .env → add your GROQ_API_KEY
```

> Get a **free** Groq key at [console.groq.com](https://console.groq.com).
> Retrieval works without it; the key is only needed for AI rationale and evaluation.

### 3. Build indexes (one-time setup)

```bash
python src/ingest.py data/dataset.pdf
```

This creates the BM25 and FAISS indexes inside `indexes/`.

### 4. Run the API

```bash
# Terminal 1
python api.py

# Terminal 2
cd frontend && npm install && npm run dev
```

Open `http://localhost:5173` to use the dashboard.

### 5. Evaluate

```bash
# Search Engine Metrics (Hit Rate & MRR)
python inference.py --input data/public_test_set.json --output results.json
python eval_script.py --results results.json

# LLM Generation Metrics (DeepEval)
python eval_openai.py
```

---

## Project Structure

```
manaksetu/
│
├── api.py                   FastAPI backend (REST API + serves React app)
├── inference.py             Batch evaluation entry point
├── eval_script.py           Retrieval metrics: Hit Rate & MRR
├── eval_openai.py           RAG quality evaluation using DeepEval (OpenAI)
├── requirements.txt
├── .env.example             Copy to .env and add your Groq key
│
├── src/
│   ├── retriever.py         The main RAG retriever (3-stage pipeline)
│   ├── ingest.py            PDF regex parser → 561 structured IS standard records
│   ├── dense_index.py       Build FAISS index (MiniLM-L6-v2 embeddings)
│   └── llm_engine.py        Groq (Llama 3.1 8B) rationale generation
│
├── frontend/                Vite + React dashboard
│
├── data/
│   ├── standards.json            561 IS standards (ground-truth corpus)
│   └── public_test_set.json      Evaluation dataset
│
└── indexes/                 Pre-built index files (large binaries git-ignored)
```

---
