import json
import os
import sys
import time
from pathlib import Path
import requests

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
IDX_DIR = ROOT / "indexes"
sys.path.insert(0, str(ROOT / "src"))

DATASET = DATA_DIR / "ragas_eval_dataset.json"
RESULTS = ROOT / "deepeval_openai_results.json"

def get_answer_from_llm(question: str, context_docs: list[dict], api_key: str) -> str:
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
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "gpt-4o-mini",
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

def run_pipeline(dataset: list[dict], api_key: str) -> list[dict]:
    from retriever import BISRetriever
    retriever = BISRetriever(index_dir=str(IDX_DIR), data_dir=str(DATA_DIR), use_dense=True, use_reranker=True)
    records = []
    for item in dataset:
        question = item["question"]
        t0 = time.perf_counter()
        result = retriever.retrieve(question, top_k=3)
        latency = time.perf_counter() - t0
        context_docs = result["primary"]
        context_strings = [
            f"{d['standard_id']} — {d['title']}. {d.get('scope', '')}".strip()
            for d in context_docs
        ]
        answer = get_answer_from_llm(question, context_docs, api_key)
        top_standard = context_docs[0]["standard_id"] if context_docs else "none"
        print(f"  [{item['id']}] {latency * 1000:.0f}ms → top: {top_standard}")
        records.append({
            "id": item["id"],
            "question": question,
            "answer": answer,
            "contexts": context_strings,
            "ground_truth": item["ground_truth"],
            "latency_ms": round(latency * 1000, 1),
        })
    return records

def build_openai_llm(api_key: str):
    from deepeval.models.base_model import DeepEvalBaseLLM
    from langchain_openai import ChatOpenAI
    class OpenAIJudge(DeepEvalBaseLLM):
        def __init__(self):
            self._model = ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0)
        def load_model(self):
            return self._model
        def generate(self, prompt: str) -> str:
            return self._model.invoke(prompt).content
        async def a_generate(self, prompt: str) -> str:
            return self.generate(prompt)
        def get_model_name(self) -> str:
            return "OpenAI/gpt-4o-mini"
    return OpenAIJudge()

def evaluate_with_deepeval(records: list[dict], api_key: str) -> dict:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualPrecisionMetric, ContextualRecallMetric
    from deepeval.test_case import LLMTestCase
    from deepeval import evaluate
    llm_judge = build_openai_llm(api_key)
    test_cases = [
        LLMTestCase(
            input=r["question"],
            actual_output=r["answer"],
            expected_output=r["ground_truth"],
            retrieval_context=r["contexts"],
        )
        for r in records
    ]
    metrics = [
        FaithfulnessMetric(threshold=0.7, model=llm_judge, include_reason=False),
        AnswerRelevancyMetric(threshold=0.7, model=llm_judge, include_reason=False),
        ContextualPrecisionMetric(threshold=0.7, model=llm_judge, include_reason=False),
        ContextualRecallMetric(threshold=0.7, model=llm_judge, include_reason=False),
    ]
    print("Running DeepEval scoring...")
    results = evaluate(test_cases, metrics)
    
    faith_scores, relevancy_scores, precision_scores, recall_scores = [], [], [], []
    for tc in results.test_results:
        for ms in tc.metrics_data:
            name = ms.name.lower()
            score = ms.score if ms.score is not None else 0.0
            if "faithfulness" in name: faith_scores.append(score)
            if "relevancy" in name: relevancy_scores.append(score)
            if "precision" in name: precision_scores.append(score)
            if "recall" in name: recall_scores.append(score)
    def avg(lst): return round(sum(lst) / len(lst), 4) if lst else 0.0
    return {
        "faithfulness": avg(faith_scores),
        "answer_relevancy": avg(relevancy_scores),
        "contextual_precision": avg(precision_scores),
        "contextual_recall": avg(recall_scores),
        "method": "DeepEval (OpenAI gpt-4o-mini)",
    }

def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    with open(DATASET) as f: dataset = json.load(f)
    records = run_pipeline(dataset, api_key)
    scores = evaluate_with_deepeval(records, api_key)
    print("\n" + "=" * 60)
    print(f"  Faithfulness        : {scores['faithfulness']:.4f}")
    print(f"  Answer Relevancy    : {scores['answer_relevancy']:.4f}")
    print(f"  Contextual Precision: {scores['contextual_precision']:.4f}")
    print(f"  Contextual Recall   : {scores['contextual_recall']:.4f}")
    print("=" * 60)
    with open(RESULTS, "w") as f:
        json.dump(scores, f, indent=2)

if __name__ == "__main__":
    main()
