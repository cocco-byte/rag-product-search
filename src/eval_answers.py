"""
Evaluate the answer step (the "G" in RAG) on held-out test queries.

Metrics:
  citation precision   share of cited products that WANDS annotators labelled Exact or Partial
                       for that query (human ground truth, works with or without an LLM)
  citation exact rate  share of cited products labelled Exact
  citation validity    share of cited ids that were actually retrieved (catches invented ids)
  numeric grounding    share of numbers in the answer found in the cited products
  faithfulness         LLM judge: share of claims supported by the context (Claude runs only)

    python -m src.eval_answers --n 60          # Claude if credentials are set, else extractive
    python -m src.eval_answers --offline       # force the extractive baseline
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR
from src.data import load_products, load_qrels, load_queries
from src.rag import answer, get_client, judge_faithfulness
from src.retrievers import SearchEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="number of test queries")
    ap.add_argument("--offline", action="store_true", help="skip Claude even if credentials exist")
    args = ap.parse_args()

    products, queries, qrels = load_products(), load_queries(), load_qrels()
    tuned = json.loads((REPORTS_DIR / "tuned.json").read_text())
    engine = SearchEngine(products)
    client = None if args.offline else get_client()

    test = queries[(queries.split == "test") & queries.query_id.isin(qrels)]
    test = test.sample(n=min(args.n, len(test)), random_state=0)

    rows = []
    for q in test.itertuples():
        res = answer(q.query, engine, client, dense_weight=tuned["dense_weight"], depth=tuned["rerank_depth"])
        judged = qrels[q.query_id]
        gains = [judged.get(c, 0) for c in res.cited_ids]
        rows.append({
            "query_id": q.query_id, "query": q.query, "mode": res.mode, "answer": res.answer,
            "cited": len(res.cited_ids), "no_good_match": res.no_good_match,
            "citation_precision": np.mean([g >= 1 for g in gains]) if gains else np.nan,
            "citation_exact_rate": np.mean([g == 2 for g in gains]) if gains else np.nan,
            **res.checks,
            "faithfulness": judge_faithfulness(client, res, products),
            "note": res.note,
        })
        print(f"[{res.mode}] {q.query} -> {len(res.cited_ids)} cited")

    df = pd.DataFrame(rows)
    mode = df["mode"].mode()[0]
    df.to_csv(REPORTS_DIR / f"answers_{mode}.csv", index=False)
    summary = {"mode": mode, "queries": len(df),
               **{c: round(float(df[c].mean()), 3) for c in
                  ["citation_precision", "citation_exact_rate", "citation_validity", "numeric_grounding"]},
               "faithfulness": (round(float(df["faithfulness"].mean()), 3)
                                if df["faithfulness"].notna().any() else None)}
    (REPORTS_DIR / f"answer_eval_{mode}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
