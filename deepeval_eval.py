"""
deepeval_eval.py  —  Evaluate ManakSetu RAG quality using DeepEval
===================================================================

What this script does (simply):
  1. Loads 10 BIS standards questions with known correct answers
  2. For each question, runs our retriever to fetch relevant IS standards
  3. Sends the question + retrieved context to an LLM to generate an answer
  4. DeepEval scores the answer on 4 metrics (see below)

The 4 metrics we measure:
  - Faithfulness      : Does the answer use only information from the retrieved context?
                        (High = no hallucinations)
  - Answer Relevancy  : Does the answer actually address the question?
                        (High = on-topic answers)
  - Contextual Precision  : Is the retrieved context focused and relevant?
                            (High = we retrieved the right standards)
  - Contextual Recall     : Does the retrieved context contain everything needed?
                            (High = we didn't miss any important standards)

How to run:
  pip install deepeval langchain-groq
  export GROQ_API_KEY=gsk_...     # free key at console.groq.com
  python deepeval_eval.py

Output:
  - Prints a score table to the terminal
  - Saves scores to deepeval_results.json
"""

import json
import os
import sys
import time
from pathlib import Path

# --- Project paths ---
ROOT     = Path(__file__).parent
DATA_DIR = ROOT / "data"
IDX_DIR  = ROOT / "indexes"
sys.path.insert(0, str(ROOT / "src"))

DATASET  = DATA_DIR / "ragas_eval_dataset.json"   # same 10-question dataset
RESULTS  = ROOT / "deepeval_results.json"


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Load API key from environment or .env file
# ─────────────────────────────────────────────────────────────────────────────

def get_groq_key() -> str | None:
    """Read GROQ_API_KEY from environment. Returns None if not set."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key = os.environ.get("GROQ_API_KEY", "").strip()
    return key if key else None


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Run the retriever + LLM on each question
# ─────────────────────────────────────────────────────────────────────────────

def get_answer_from_llm(question: str, context_docs: list[dict], api_key: str) -> str:
    """
    Ask Groq (Llama 3.1 8B) to answer the question using retrieved IS standards.
    We pass the context explicitly so the LLM cannot make up information.
    """
    import requests

    # Build context text from top-3 retrieved standards
    context = "\n\n".join(
        f"Standard: {d['standard_id']} — {d['title']}\nScope: {d.get('scope', 'N/A')}"
        for d in context_docs[:3]
    )

    prompt = (
        f"Context (BIS Standards):\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using ONLY the information in the context. "
        "Mention the IS standard number in your answer."
    )

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "llama-3.1-8b-instant",
            "messages": [
                {"role": "system", "content": "You are a BIS compliance expert. Answer only from the given context."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 250,
        },
        timeout=20,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def run_pipeline(dataset: list[dict], api_key: str | None) -> list[dict]:
    """
    For each question:
      1. Retrieve top-3 IS standards using BISRetriever (BM25 + FAISS + CrossEncoder)
      2. Generate an answer using Groq LLM
      3. Collect everything into a record for DeepEval
    """
    from retriever import BISRetriever

    print("Loading retriever indexes (BM25 + FAISS + CrossEncoder)...")
    retriever = BISRetriever(
        index_dir=str(IDX_DIR),
        data_dir=str(DATA_DIR),
        use_dense=True,
        use_reranker=True,
    )
    print(f"Retriever ready. Processing {len(dataset)} questions...\n")

    records = []
    for item in dataset:
        question     = item["question"]
        ground_truth = item["ground_truth"]

        # --- Retrieve relevant IS standards ---
        t0      = time.perf_counter()
        result  = retriever.retrieve(question, top_k=3)
        latency = time.perf_counter() - t0

        context_docs = result["primary"]

        # Context as plain strings (what DeepEval needs)
        context_strings = [
            f"{d['standard_id']} — {d['title']}. {d.get('scope', '')}".strip()
            for d in context_docs
        ]

        # --- Generate answer ---
        if api_key:
            try:
                answer = get_answer_from_llm(question, context_docs, api_key)
            except Exception as e:
                print(f"  [warn] LLM call failed ({e}), using top standard as answer.")
                top = context_docs[0] if context_docs else {}
                answer = f"{top.get('standard_id', 'N/A')} — {top.get('title', '')}. {top.get('scope', '')[:200]}"
        else:
            # No API key: use the top retrieved standard as the answer
            top    = context_docs[0] if context_docs else {}
            answer = f"{top.get('standard_id', 'N/A')} — {top.get('title', '')}. {top.get('scope', '')[:200]}"

        top_standard = context_docs[0]["standard_id"] if context_docs else "none"
        print(f"  [{item['id']}] {latency * 1000:.0f}ms → top: {top_standard}")

        records.append({
            "id":           item["id"],
            "question":     question,
            "answer":       answer,
            "contexts":     context_strings,
            "ground_truth": ground_truth,
            "latency_ms":   round(latency * 1000, 1),
        })

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Score with DeepEval
# ─────────────────────────────────────────────────────────────────────────────

def build_groq_llm(api_key: str):
    """
    Wrap Groq (Llama 3.1) as a DeepEval-compatible LLM judge.
    DeepEval uses this to score answers — it's the 'grader' for our RAG pipeline.
    """
    from deepeval.models.base_model import DeepEvalBaseLLM
    from langchain_groq import ChatGroq

    class GroqJudge(DeepEvalBaseLLM):
        """Llama 3.1 8B via Groq — used as the LLM judge for DeepEval metrics."""

        def __init__(self):
            self._model = ChatGroq(
                model="llama-3.1-8b-instant",
                api_key=api_key,
                temperature=0,
            )

        def load_model(self):
            return self._model

        def generate(self, prompt: str) -> str:
            return self._model.invoke(prompt).content

        async def a_generate(self, prompt: str) -> str:
            # DeepEval requires async support; we wrap the sync call
            return self.generate(prompt)

        def get_model_name(self) -> str:
            return "Groq/llama-3.1-8b-instant"

    return GroqJudge()


def evaluate_with_deepeval(records: list[dict], api_key: str | None) -> dict:
    """
    Score each question-answer pair using DeepEval's 4 RAG metrics.
    Returns average scores across all 10 questions.
    """
    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            FaithfulnessMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
        )
        from deepeval.test_case import LLMTestCase
        from deepeval import evaluate
    except ImportError:
        print("\n[error] DeepEval not installed. Run: pip install deepeval")
        print("Falling back to heuristic scoring.\n")
        return heuristic_scores(records)

    # Set up the LLM judge
    llm_judge = None
    if api_key:
        try:
            llm_judge = build_groq_llm(api_key)
            print("\nUsing Groq (Llama 3.1 8B) as DeepEval LLM judge.")
        except Exception as e:
            print(f"\n[warn] Could not set up Groq judge ({e}).")
            print("Falling back to heuristic scoring.\n")
            return heuristic_scores(records)
    else:
        print("\n[warn] No GROQ_API_KEY found. Using heuristic scoring.")
        return heuristic_scores(records)

    # Build DeepEval test cases — one per question
    test_cases = [
        LLMTestCase(
            input=r["question"],
            actual_output=r["answer"],
            expected_output=r["ground_truth"],
            retrieval_context=r["contexts"],
        )
        for r in records
    ]

    # Define the 4 metrics (threshold = minimum acceptable score)
    metrics = [
        FaithfulnessMetric(threshold=0.7, model=llm_judge, include_reason=True),
        AnswerRelevancyMetric(threshold=0.7, model=llm_judge, include_reason=True),
        ContextualPrecisionMetric(threshold=0.7, model=llm_judge, include_reason=True),
        ContextualRecallMetric(threshold=0.7, model=llm_judge, include_reason=True),
    ]

    print("Running DeepEval scoring (this calls the LLM judge for each question)...\n")
    results = evaluate(test_cases, metrics)

    # Collect per-question scores and average them
    faith_scores, relevancy_scores, precision_scores, recall_scores = [], [], [], []
    for tc in results.test_results:
        for ms in tc.metrics_data:
            name  = ms.name.lower()
            score = ms.score if ms.score is not None else 0.0
            if "faithfulness"  in name: faith_scores.append(score)
            if "relevancy"     in name: relevancy_scores.append(score)
            if "precision"     in name: precision_scores.append(score)
            if "recall"        in name: recall_scores.append(score)

    def avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    return {
        "faithfulness":         avg(faith_scores),
        "answer_relevancy":     avg(relevancy_scores),
        "contextual_precision": avg(precision_scores),
        "contextual_recall":    avg(recall_scores),
        "method":               "DeepEval (Groq / Llama 3.1 8B judge)",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Fallback: heuristic scoring (no LLM needed)
# Used when API key is missing or DeepEval is not installed.
# ─────────────────────────────────────────────────────────────────────────────

def heuristic_scores(records: list[dict]) -> dict:
    """
    Simple rule-based scoring for when no API key is available.

    Logic:
      - Faithfulness     : Does the answer mention IS standards that were in the context?
      - Answer Relevancy : Does the answer contain any IS standard number at all?
      - Context Precision: Does the top retrieved context share IS numbers with ground truth?
      - Context Recall   : Does any retrieved context mention the correct IS number?
    """
    import re

    faith, relevancy, precision, recall = [], [], [], []

    for r in records:
        answer   = r["answer"].lower()
        contexts = [c.lower() for c in r["contexts"]]
        gt       = r["ground_truth"].lower()

        # IS numbers mentioned in each piece of text
        ans_is  = set(re.findall(r"is\s*\d+", answer))
        ctx_is  = set(n for c in contexts for n in re.findall(r"is\s*\d+", c))
        gt_is   = set(re.findall(r"is\s*\d+", gt))
        top_is  = set(re.findall(r"is\s*\d+", contexts[0])) if contexts else set()

        # Faithfulness: fraction of answer IS numbers that came from context
        faith.append(len(ans_is & ctx_is) / max(len(ans_is), 1))

        # Relevancy: does the answer mention any IS number?
        relevancy.append(1.0 if ans_is else 0.0)

        # Precision: fraction of top-context IS numbers that match ground truth
        precision.append(len(gt_is & top_is) / max(len(top_is), 1) if top_is else 0.0)

        # Recall: fraction of ground-truth IS numbers found in any context
        recall.append(len(gt_is & ctx_is) / max(len(gt_is), 1))

    def avg(lst):
        return round(sum(lst) / len(lst), 4)

    return {
        "faithfulness":         avg(faith),
        "answer_relevancy":     avg(relevancy),
        "contextual_precision": avg(precision),
        "contextual_recall":    avg(recall),
        "method":               "Heuristic (no LLM judge — set GROQ_API_KEY for full DeepEval)",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Print and save results
# ─────────────────────────────────────────────────────────────────────────────

def print_report(scores: dict, records: list[dict]):
    avg_latency = sum(r["latency_ms"] for r in records) / len(records)

    print("\n" + "=" * 60)
    print("  MANAKSETU — DEEPEVAL RESULTS")
    print("=" * 60)
    print(f"  Questions evaluated : {len(records)}")
    print(f"  Avg latency         : {avg_latency:.1f} ms  (retrieval only)")
    print(f"  Scoring method      : {scores['method']}")
    print("-" * 60)
    print(f"  Faithfulness        : {scores['faithfulness']:.4f}   (answers grounded in context)")
    print(f"  Answer Relevancy    : {scores['answer_relevancy']:.4f}   (answers address the question)")
    print(f"  Contextual Precision: {scores['contextual_precision']:.4f}   (retrieved context is on-topic)")
    print(f"  Contextual Recall   : {scores['contextual_recall']:.4f}   (context covers the answer)")
    print("=" * 60)

    print("\nPer-question results:")
    for r in records:
        top = r["contexts"][0][:55] if r["contexts"] else "—"
        print(f"  [{r['id']}]  {r['latency_ms']:>6.0f}ms  {top}...")


def save_report(scores: dict, records: list[dict]):
    output = {
        "summary": scores,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in records) / len(records), 1),
        "num_questions": len(records),
        "per_question": records,
    }
    with open(RESULTS, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n✅ Results saved → {RESULTS.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("ManakSetu — DeepEval RAG Evaluation")
    print("=" * 60)

    if not DATASET.exists():
        print(f"[error] Dataset not found: {DATASET}")
        print("Make sure data/ragas_eval_dataset.json exists.")
        sys.exit(1)

    with open(DATASET) as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} evaluation questions.\n")

    api_key = get_groq_key()
    records = run_pipeline(dataset, api_key)
    scores  = evaluate_with_deepeval(records, api_key)

    print_report(scores, records)
    save_report(scores, records)


if __name__ == "__main__":
    main()
