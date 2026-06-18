"""
eval/run_eval.py

Full RAG evaluation pipeline matching professional audit standards:

  Layer 1 — Retrieval metrics (no LLM needed):
    - Precision@k  : fraction of top-k chunks that are relevant
    - MRR          : how high does the first relevant chunk rank?
    - NDCG@k       : ranking quality — relevant chunks should rank higher

  Layer 2 — RAGAS (LLM-based generation quality):
    - Faithfulness      : did the LLM stay grounded in retrieved context?
    - Answer Relevancy  : is the answer relevant to the question?
    - Context Precision : were the right chunks retrieved?
    - Context Recall    : were all needed chunks retrieved?

  Layer 3 — DeepEval (assertion-based):
    - Faithfulness metric (cross-validated against RAGAS)
    - Answer relevancy metric

This matches the audit process described on the website:
"We test using Precision@k, MRR, NDCG, faithfulness and relevance
scoring via RAGAS and DeepEval against your real-world query patterns."

Usage:
    export OPENAI_API_KEY=your-key
    python eval/run_eval.py --pdf your_document.pdf
"""
from langchain_openai import OpenAIEmbeddings
import os
import sys
import argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings as LCEmbeddings

from deepeval import evaluate as deepeval_evaluate
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

from rag.loader import load_pdf
from rag.retriever import build_index, retrieve
from rag.generator import generate_answer
from eval.retrieval_metrics import compute_all
from ragas.metrics import answer_relevancy
answer_relevancy.strictness = 1

# ── Thresholds ─────────────────────────────────────────────────────────────────
THRESHOLDS = {
    "faithfulness":       0.75,
    "answer_relevancy":   0.75,
    "context_precision":  0.70,
    "context_recall":     0.70,
    "precision_at_k":     0.40,
    "mrr":                0.70,
    "ndcg_at_k":          0.65,
}

# ── Test questions — edit to match your PDF ────────────────────────────────────
TEST_QUESTIONS = [
    {
        "question": "In which company did this person work in Abu dhabi?",
        "ground_truth": (
            "Senior System Analyst / AI Platforms Statistics Centre - Abu Dhabi · Full-time, UAE (Nov 2022- Present)"
        ),
    },
    {
        "question": "In which company did he Led cross-functional team of 8 developers?",
        "ground_truth": (
            """ TRG Tech, Lahore, Pakistan (June 2015 - June 2018)
Led cross-functional team of 8 developers (Full Stack, iOS, Android) delivering enterprise applications for international
clients. """
        ),
    },
    {
        "question": "What skills does this person have?",
        "ground_truth": (
            "AI enerative AI & LLMs, RAG & Vector Search, Conversational AI & NLP, MLOps & AI Engineering"
        ),
    },
]


# ── Step 1: Load PDF and run RAG pipeline ─────────────────────────────────────

def build_rag_results(pdf_path: str, api_key: str, top_k: int) -> list[dict]:
    print(f"\n[1/4] Loading PDF: {pdf_path}")
    with open(pdf_path, "rb") as f:
        class FileWrapper:
            def read(self): return f.read()
        chunks = load_pdf(FileWrapper(), 300, 100)
    print(f"      Indexed {len(chunks)} chunks")

    _, embeddings = build_index(chunks, api_key)

    print("\n[2/4] Running test questions through RAG pipeline...")
    results = []
    for i, tc in enumerate(TEST_QUESTIONS):
        print(f"  [{i+1}/{len(TEST_QUESTIONS)}] {tc['question']}")
        retrieved = retrieve(tc["question"], chunks, embeddings, api_key, top_k)
        answer = generate_answer(tc["question"], retrieved, api_key)
        results.append({
            "question":     tc["question"],
            "answer":       answer,
            "contexts":     retrieved,
            "ground_truth": tc["ground_truth"],
        })
    return results


# ── Step 2: Retrieval metrics (Precision@k, MRR, NDCG) ───────────────────────

def run_retrieval_metrics(results: list[dict], k: int) -> pd.DataFrame:
    print("\n[3/4] Computing retrieval metrics (Precision@k, MRR, NDCG)...")
    rows = []
    for r in results:
        metrics = compute_all(r["contexts"], r["ground_truth"], k=k)
        rows.append({
            "question":      r["question"],
            **metrics,
        })
        print(
            f"  {r['question'][:55]:55s} | "
            f"P@{k}={metrics[f'precision_at_{k}']:.2f} | "
            f"MRR={metrics['mrr']:.2f} | "
            f"NDCG@{k}={metrics[f'ndcg_at_{k}']:.2f}"
        )
    return pd.DataFrame(rows)


# ── Step 3: RAGAS (faithfulness, relevancy, precision, recall) ────────────────

def run_ragas(results: list[dict]) -> pd.DataFrame:
    print("\n[4/4] Running RAGAS + DeepEval evaluation...")

    dataset = Dataset.from_dict({
        "user_input":          [r["question"]     for r in results],
        "response":            [r["answer"]       for r in results],
        "retrieved_contexts":  [r["contexts"]     for r in results],
        "reference":           [r["ground_truth"] for r in results],
    })

    # RAGAS v0.2+ requires explicit LLM and embeddings — avoids embed_query error
    # ragas_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o", temperature=0.2, n=1))
    # ragas_embeddings = LangchainEmbeddingsWrapper(LCEmbeddings(model="text-embedding-3-small"))

    # Use a DIFFERENT, cheaper model for evaluation
    ragas_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model="gpt-4o-mini",  # different from your gpt-4o generator
            temperature=0.5,  # higher temp = more question phrasing diversity
            n=1  # keep n=1 since API doesn't support n>1 well
        )
    )

    # Also upgrade embeddings for better cosine similarity discrimination
    ragas_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-large")  # larger = better similarity
    )

    ragas_result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )

    df = ragas_result.to_pandas()
    df.rename(columns={
        "user_input": "question", "response": "answer",
        "retrieved_contexts": "contexts", "reference": "ground_truth",
    }, inplace=True)


    # Re-attach original columns if RAGAS dropped them
    for col in ["question", "answer", "contexts", "ground_truth"]:
        if col not in df.columns:
            df[col] = [r[col] for r in results]

    return df


# ── Step 4: DeepEval (cross-validation layer) ─────────────────────────────────

def run_deepeval(results: list[dict], api_key: str) -> pd.DataFrame:
    os.environ["OPENAI_API_KEY"] = api_key

    faithfulness_metric  = FaithfulnessMetric(threshold=0.75, model="gpt-4o", include_reason=True)
    relevancy_metric     = AnswerRelevancyMetric(threshold=0.75, model="gpt-4o", include_reason=True)

    test_cases = [
        LLMTestCase(
            input=r["question"],
            actual_output=r["answer"],
            retrieval_context=r["contexts"],
        )
        for r in results
    ]

    rows = []
    for i, (tc, r) in enumerate(zip(test_cases, results)):
        faithfulness_metric.measure(tc)
        relevancy_metric.measure(tc)
        rows.append({
            "question":                r["question"],
            "deepeval_faithfulness":   faithfulness_metric.score,
            "deepeval_faithfulness_reason": faithfulness_metric.reason,
            "deepeval_relevancy":      relevancy_metric.score,
            "deepeval_relevancy_reason": relevancy_metric.reason,
            "deepeval_faith_pass":     faithfulness_metric.score >= 0.75,
            "deepeval_rel_pass":       relevancy_metric.score >= 0.75,
        })
        print(
            f"  [{i+1}] Faith={faithfulness_metric.score:.2f} "
            f"Rel={relevancy_metric.score:.2f} — {r['question'][:50]}"
        )

    return pd.DataFrame(rows)


# ── Reporting ──────────────────────────────────────────────────────────────────

def print_summary(df_combined: pd.DataFrame, k: int):
    print("\n" + "═" * 55)
    print("  FULL AUDIT SUMMARY")
    print("═" * 55)

    metric_labels = [
        (f"precision_at_{k}", f"Precision@{k}       "),
        ("mrr",               "MRR                "),
        (f"ndcg_at_{k}",      f"NDCG@{k}            "),
        ("faithfulness",      "Faithfulness (RAGAS)"),
        ("answer_relevancy",  "Relevancy (RAGAS)   "),
        ("context_precision", "Ctx Precision (RAGAS)"),
        ("context_recall",    "Ctx Recall (RAGAS)  "),
        ("deepeval_faithfulness", "Faithfulness (DeepEval)"),
        ("deepeval_relevancy",    "Relevancy (DeepEval)   "),
    ]

    for col, label in metric_labels:
        if col not in df_combined.columns:
            continue
        avg = df_combined[col].mean()
        threshold = THRESHOLDS.get(col.replace("deepeval_", ""), 0.75)
        status = "✅" if avg >= threshold else "❌"
        print(f"  {status} {label}: {avg:.2f}  (threshold: {threshold})")

    print("═" * 55 + "\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def run_evaluation(pdf_path: str, api_key: str, top_k: int = 1):
    results      = build_rag_results(pdf_path, api_key, top_k)
    print(results)
    for r in results:
        assert isinstance(r["contexts"], list)
    df_retrieval = run_retrieval_metrics(results, k=top_k)
    df_ragas     = run_ragas(results)
    df_deepeval  = run_deepeval(results, api_key)

    # Merge all three dataframes on question
    df_combined = df_retrieval.merge(df_ragas,    on="question", how="left", suffixes=("", "_ragas"))
    df_combined = df_combined.merge(df_deepeval,  on="question", how="left", suffixes=("", "_dv"))

    os.makedirs("eval", exist_ok=True)
    df_combined.to_csv("eval/results.csv", index=False)
    print(f"\n  Full results saved → eval/results.csv")

    print_summary(df_combined, k=top_k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf",   required=True, help="Path to PDF file")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: set OPENAI_API_KEY environment variable")
        sys.exit(1)

    run_evaluation(args.pdf, api_key, args.top_k)
