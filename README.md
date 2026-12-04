# Product Search + RAG on Real Wayfair Data (WANDS)

Hybrid search and cited answers over **42,994 real Wayfair products**, measured against **233K human
relevance judgments** for 480 real customer queries
([WANDS](https://github.com/wayfair/WANDS), Wayfair's public search benchmark).

A shopper types "mid century walnut nightstand". The system:

1. **Retrieves** candidates two ways: BM25 keyword search and dense embeddings (`bge-small-en-v1.5`).
2. **Fuses** the two lists with reciprocal rank fusion (RRF).
3. **Reranks** the top candidates with a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
4. **Answers** with Claude (`claude-opus-5-5`) using structured output: a short answer plus the product
   ids it cites. Every answer is then **checked**: cited ids must come from the retrieved set, and
   numbers in the answer must appear in the cited products.

Every stage is measured, because RAG quality is capped by retrieval quality.

![Retrieval comparison](reports/figures/retrieval_comparison.png)

## Key results

Held-out **test** queries (257). The two tuning knobs (fusion weight, rerank depth) were chosen on the
separate **dev** half (223 queries), then test was scored once.

| Method | NDCG@10 | Recall@10 | Recall@50 | MRR | Latency / query (CPU) |
|---|---|---|---|---|---|
| BM25 (keyword) | 0.696 | 0.293 | 0.560 | 0.750 | 1 ms |
| Dense (bge-small) | 0.714 | 0.289 | 0.515 | 0.742 | 9 ms |
| Hybrid (RRF) | 0.751 | 0.309 | 0.562 | 0.753 | 10 ms |
| **Hybrid + cross-encoder rerank** | **0.763** | **0.313** | **0.562** | **0.792** | ~350 ms |

- **Hybrid + rerank lifts NDCG@10 by 9.6% over BM25** (0.696 → 0.763). Most of the gain, +7.9%, comes
  from the cheap fusion step; the cross-encoder adds the rest and mostly improves the very top result (MRR 0.753 → 0.792).
- Neither retriever wins alone. BM25 and dense score within 0.02 of each other, but they fail on
  **different** queries, which is why fusing them works.
- Per query, hybrid + rerank beats BM25 on **128** test queries, loses on **47**, ties on 82.
- On queries containing numbers ("3 1/2 inch drawer pull", "5 drawer chest"), NDCG@10 rises from
  0.658 (BM25) to **0.797**.

![Per-query change](reports/figures/per_query_change.png)

**Where each retriever wins (real test queries):**

| Query | BM25 | Dense | Hybrid + rerank | Why |
|---|---|---|---|---|
| chabely 5 draw chest | 0.34 | 1.00 | 0.93 | typo ("draw" → drawer); embeddings tolerate it |
| donaldson teak couch | 0.22 | 0.64 | 1.00 | catalog says "sofa", shopper says "couch" |
| small curtain rods | 0.00 | 0.40 | 0.63 | meaning over exact words |
| trinaic towel rod | 1.00 | 0.24 | 0.46 | rare brand name; only exact keyword match finds it |
| bathroom vanity knobs | 0.71 | 0.00 | 0.31 | dense drifts to "vanities"; the fusion keeps it partly |

### Answer quality

60 test queries, citations scored against the **human labels**. These numbers come from the offline
extractive mode (top 3 reranked products, no generation), so they measure what retrieval hands the LLM:

| Metric | Result |
|---|---|
| Cited products judged relevant (Exact or Partial) by annotators | **91.7%** |
| Cited products judged an Exact match | 53.3% |
| Cited ids that were actually retrieved | 100% |
| Numbers in the answer found in the cited products | 100% |

With Claude credentials, `python -m src.eval_answers` runs the same evaluation on Claude's answers and
adds an **LLM judge for faithfulness** (share of claims supported by the retrieved context).

## How it works

```
WANDS products (43K) ── src/data.py ── 3 text views per product:
                                         search_text  (BM25: name, category, attributes, description)
                                         embed_text   (bi-encoder: name, class, key attributes, short)
                                         rerank_text  (cross-encoder: name, attributes, description start)
query
  ├── BM25 top 100 ───────┐
  ├── dense top 100 ──────┴─ RRF fusion ── cross-encoder rerank (top 20) ── top 8
  │                                                                          │
  └──────────────────────────────── src/rag.py: Claude structured answer + citations
                                                 checks: citation validity, numeric grounding
                                                 optional LLM judge: faithfulness
```

### Design decisions

- **Evaluation first.** WANDS provides graded human labels (Exact = 2, Partial = 1, Irrelevant = 0), so
  every choice is measured with NDCG@10, Recall@10/50 and MRR, not by eyeballing results.
- **Dev/test split.** Queries are split deterministically by hashed id. The fusion weight
  (tried 0.5 to 3) and rerank depth (10 to 100) were tuned on dev only; test was scored once.
- **RRF instead of score blending.** BM25 scores and cosine similarities sit on different scales; RRF uses
  only ranks, so it needs no calibration. The tuned dense weight was 1.0 (equal votes).
- **Rerank only a short list.** A cross-encoder reads query and product together, which is accurate but
  slow. On dev, depth 20 scored the same as depth 50 (0.741 vs 0.740 NDCG@10) at less than half the cost.
- **Clean product text.** WANDS has ~400 attribute keys, most of them compliance and packaging fields
  ("tscatitlevicompliantformaldehydeemissions"). Only shopper-facing attributes (colour, material, style,
  size…) go into the embedding text, keeping it within bge-small's token budget.
- **Structured, checkable answers.** Claude returns a Pydantic-validated object (answer, cited ids,
  `no_good_match`), so citations can be verified in code rather than parsed out of prose.
- **Graceful degradation.** With no credentials, on a refusal, or on an API error, the app falls back to an
  extractive answer from the top products and says so. Server-side refusal fallbacks are enabled
  (`fallbacks="default"`), so a false-positive refusal is retried on another model instead of failing.

### Honest limitations

- WANDS labels cover only the products annotators saw (a pooled sample). Unlabelled products are counted
  as irrelevant, which understates every method, most of all for ones that surface different products.
- The reranker is a general web-search model (MS MARCO), not fine-tuned on product data; it helps less
  than fusion does. Fine-tuning it on WANDS dev labels is the obvious next step.
- Latency is measured on a laptop CPU. Rerank cost grows with depth and would move to a GPU in production.
- The Claude answer path is tested with a fake client; the reported answer metrics are from the offline
  extractive mode because no API credentials were available while building this.

## Run it

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt                  # Python 3.11
python scripts/download_data.py                  # ~97 MB from Wayfair's WANDS repository
python -m src.evaluate                           # ~30 min on CPU: embeds 43K products, tunes, scores
python -m src.eval_answers --n 60                # answer evaluation (Claude if signed in, else extractive)
streamlit run app/app.py
pytest -q                                        # 15 unit tests
```

To use Claude for answers:

```
ant auth login   # or set ANTHROPIC_API_KEY
```

## Repository layout

```
src/config.py        models, fusion constant, rerank depth, relevance gains
src/data.py          WANDS loading, product text views, dev/test split, relevance labels
src/retrievers.py    BM25, dense, RRF fusion, cross-encoder rerank, SearchEngine
src/metrics.py       NDCG@k, Recall@k, MRR with graded relevance
src/evaluate.py      tune on dev, report on test, figures
src/rag.py           Claude structured answers, citation checks, LLM judge, offline fallback
src/eval_answers.py  answer evaluation against human labels
app/app.py           Streamlit demo (search, answer, evaluation tab)
reports/             results tables, tuning, per-query scores, figures
tests/               unit tests (metrics, fusion, data, answer checks, Claude call wiring)
```

## Data

[WANDS: Wayfair ANnotation DataSet](https://github.com/wayfair/WANDS) (Chen et al., ECIR 2022),
MIT licence. Raw data is not stored in this repository.

## Author

**Anandita Gupta**, Integrated M.Sc. Mathematics and Computing, BIT Mesra
· [LinkedIn](https://www.linkedin.com/in/anandita-gupta-46222b257/) · [GitHub](https://github.com/cocco-byte)
