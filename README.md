# PDF RAG Eval Suite

A production-grade RAG (Retrieval-Augmented Generation) evaluation pipeline that audits PDF question-answering systems across three independent layers: retrieval quality, generation quality via RAGAS, and assertion-based validation via DeepEval.

## What it measures

| Layer | Metric | What it checks |
|---|---|---|
| 1 — Retrieval | Precision@k | Fraction of top-k chunks that are relevant |
| 1 — Retrieval | MRR | Is the first relevant chunk ranked first? |
| 1 — Retrieval | NDCG@k | Are relevant chunks ranked above irrelevant ones? |
| 2 — RAGAS | Faithfulness | Does the answer stay grounded in retrieved context? |
| 2 — RAGAS | Answer Relevancy | Does the answer actually address the question asked? |
| 2 — RAGAS | Context Precision | Are the most relevant chunks ranked highest? |
| 2 — RAGAS | Context Recall | Were all necessary chunks retrieved? |
| 3 — DeepEval | Faithfulness | Cross-validates RAGAS faithfulness via assertion scoring |
| 3 — DeepEval | Answer Relevancy | Assertion-based relevancy (independent of RAGAS) |

## Architecture

```
PDF
 └─▶ loader.py          — extract text, split into overlapping chunks
      └─▶ retriever.py  — embed chunks (text-embedding-3-small), cosine similarity retrieval
           └─▶ generator.py — GPT-4o grounded answer generation (temperature=0)
                └─▶ run_eval.py
                     ├── Layer 1: retrieval_metrics.py  (no LLM, pure string matching)
                     ├── Layer 2: RAGAS evaluate()      (gpt-4o-mini evaluator)
                     └── Layer 3: DeepEval measure()    (gpt-4o evaluator)
```

## Key design decisions

**Separate generator and evaluator models.** GPT-4o generates answers; GPT-4o-mini evaluates them. Using the same model for both inflates scores — the evaluator mirrors the generator's phrasing patterns, suppressing cosine similarity variance in RAGAS answer relevancy.

**RAGAS answer relevancy uses a reverse-question trick.** It takes your generated answer, asks the LLM to reverse-generate N questions from it, then measures cosine similarity between those reverse-questions and the original question. This means answer phrasing must mirror the question's key nouns — an answer that drops the word "company" when asked "in which company..." scores near zero regardless of factual correctness.

**Contexts stored as `list[str]`, not joined string.** RAGAS Context Precision requires a list to rank chunk ordering. Passing a single joined string makes RAGAS treat all context as one chunk and disables ordering-based scoring.

**RAGAS v0.2+ column names.** Dataset must use `user_input`, `response`, `retrieved_contexts`, `reference` — not the v0.1 names (`question`, `answer`, `contexts`, `ground_truth`).

## Setup

```bash
git clone <your-repo-url>
cd pdf-rag-demo
python -m venv llm-env
source llm-env/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=your-key
```

## Run evaluation

```bash
python eval/run_eval.py --pdf your_document.pdf --top-k 3
```

Results saved to `eval/results.csv`.

## Thresholds

```python
THRESHOLDS = {
    "faithfulness":      0.75,
    "answer_relevancy":  0.75,
    "context_precision": 0.70,
    "context_recall":    0.70,
    "precision_at_k":    0.40,   # realistic for k=3, single-answer questions
    "mrr":               0.70,
    "ndcg_at_k":         0.65,
}
```

Note on Precision@k: with single-answer questions and k=3, the floor is 0.33 (1 relevant chunk out of 3). A threshold of 0.75 would require 2-3 relevant chunks per question, which only applies to multi-part answers. MRR=1.00 is the more meaningful signal for single-answer retrieval.

## Project structure

```
pdf-rag-demo/
├── rag/
│   ├── loader.py            # PDF extraction and chunking
│   ├── retriever.py         # Embedding + cosine similarity retrieval
│   └── generator.py         # GPT-4o answer generation
├── eval/
│   ├── run_eval.py          # Main evaluation pipeline
│   └── retrieval_metrics.py # Precision@k, MRR, NDCG (no LLM)
├── requirements.txt
└── README.md
```

## Sample results (resume PDF)

```
✅ MRR                    : 1.00  (threshold: 0.70)
✅ NDCG@3                 : 1.00  (threshold: 0.75)
✅ Faithfulness (RAGAS)   : 1.00  (threshold: 0.75)
✅ Ctx Precision (RAGAS)  : 0.83  (threshold: 0.70)
✅ Ctx Recall (RAGAS)     : 1.00  (threshold: 0.70)
✅ Faithfulness (DeepEval): 1.00  (threshold: 0.75)
✅ Relevancy (DeepEval)   : 0.97  (threshold: 0.75)
```

## What I learned building this

- RAGAS and DeepEval measuring the same thing (relevancy) can give wildly different scores — RAGAS uses embedding cosine similarity on reverse-generated questions; DeepEval uses assertion counting. They are not interchangeable.
- Chunking strategy has outsized impact on retrieval. chunk_size=300, overlap=10 destroyed MRR for a skills section because the relevant text was split across chunks with insufficient overlap. chunk_size=500, overlap=150 (30% overlap) restored MRR to 1.00.
- The "LLM returned 1 generation instead of requested 3" RAGAS warning is not cosmetic — it means relevancy is computed from 1 reverse-question instead of 3, making the metric 3x more noisy. Fix: `answer_relevancy.strictness = 1`.