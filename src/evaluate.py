"""
Retrieval evaluation on WANDS human relevance labels.

1. Run BM25, dense, hybrid (RRF) and hybrid + cross-encoder rerank for every query.
2. Tune the two knobs (dense weight in the fusion, rerank depth) on the DEV queries only.
3. Report every method once on the held-out TEST queries, plus latency and per-query wins/losses.

    python -m src.evaluate
"""
from __future__ import annotations

import json
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import FIG_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from src.data import load_products, load_qrels, load_queries  # noqa: E402
from src.metrics import evaluate_run, ndcg_at_k  # noqa: E402
from src.retrievers import SearchEngine, rrf_fuse  # noqa: E402

DENSE_WEIGHTS = [0.5, 1.0, 1.5, 2.0, 3.0]
DEPTHS = [10, 20, 50, 100]
LABELS = {"bm25": "BM25 (keyword)", "dense": "Dense (bge-small)", "hybrid": "Hybrid (RRF)",
          "rerank": "Hybrid + cross-encoder"}


def main():
    t0 = time.time()
    products, queries, qrels = load_products(), load_queries(), load_qrels()
    queries = queries[queries["query_id"].isin(qrels)].reset_index(drop=True)
    print(f"{len(products):,} products, {len(queries)} labelled queries "
          f"({(queries.split == 'dev').sum()} dev / {(queries.split == 'test').sum()} test)")

    engine = SearchEngine(products, with_reranker=True)
    print(f"index ready in {time.time() - t0:.0f}s")

    qids, texts = queries["query_id"].tolist(), queries["query"].tolist()
    t = time.time()
    q_emb = engine.dense.encode_queries(texts)
    enc_ms = (time.time() - t) / len(texts) * 1000

    lat = {"bm25": [], "dense": []}
    bm25_runs, dense_runs = {}, {}
    for qid, text, emb in zip(qids, texts, q_emb):
        t = time.perf_counter(); bm25_runs[qid] = engine.bm25.search(text, 100)[0]
        lat["bm25"].append(time.perf_counter() - t)
        t = time.perf_counter(); dense_runs[qid] = engine.dense.search(text, 100, q_emb=emb)[0]
        lat["dense"].append(time.perf_counter() - t + enc_ms / 1000)

    dev = set(queries.loc[queries.split == "dev", "query_id"])
    test = set(queries.loc[queries.split == "test", "query_id"])
    sub = lambda run, ids: {q: r for q, r in run.items() if q in ids}  # noqa: E731

    # --- tune fusion weight on dev ---------------------------------------------------------
    tuning = []
    for w in DENSE_WEIGHTS:
        run = {q: rrf_fuse([bm25_runs[q], dense_runs[q]], weights=[1.0, w]) for q in qids}
        tuning.append({"knob": "dense_weight", "value": w, **evaluate_run(sub(run, dev), qrels)})
    best_w = max((r for r in tuning if r["knob"] == "dense_weight"), key=lambda r: r["NDCG@10"])["value"]
    hybrid_runs = {q: rrf_fuse([bm25_runs[q], dense_runs[q]], weights=[1.0, best_w]) for q in qids}
    print(f"dense weight tuned on dev: {best_w}")

    # --- cross-encoder scores for the top 100 hybrid candidates, once per query --------------
    ce_scores, ce_time = {}, {}
    for i, (qid, text) in enumerate(zip(qids, texts)):
        cands = hybrid_runs[qid][:max(DEPTHS)]
        t = time.perf_counter()
        ce_scores[qid] = np.asarray(engine.reranker.model.predict(
            [(text, engine.reranker.texts[p]) for p in cands], batch_size=64, show_progress_bar=False))
        ce_time[qid] = (time.perf_counter() - t) / len(cands)     # seconds per pair
        if (i + 1) % 100 == 0:
            print(f"  reranked {i + 1}/{len(qids)} queries ({time.time() - t0:.0f}s)")

    def reranked(qid, depth):
        cands = hybrid_runs[qid]
        head, tail = cands[:depth], cands[depth:]
        order = np.argsort(-ce_scores[qid][:len(head)], kind="stable")
        return [head[i] for i in order] + tail

    for d in DEPTHS:
        run = {q: reranked(q, d) for q in qids}
        tuning.append({"knob": "rerank_depth", "value": d, **evaluate_run(sub(run, dev), qrels)})
    best_d = int(max((r for r in tuning if r["knob"] == "rerank_depth"), key=lambda r: r["NDCG@10"])["value"])
    rerank_runs = {q: reranked(q, best_d) for q in qids}
    print(f"rerank depth tuned on dev: {best_d}")

    pair_s = float(np.mean(list(ce_time.values())))
    fuse_s = np.mean(lat["bm25"]) + np.mean(lat["dense"])
    latency_ms = {"bm25": np.mean(lat["bm25"]) * 1000, "dense": np.mean(lat["dense"]) * 1000,
                  "hybrid": fuse_s * 1000, "rerank": (fuse_s + pair_s * best_d) * 1000}

    # --- report once on test ------------------------------------------------------------------
    runs = {"bm25": bm25_runs, "dense": dense_runs, "hybrid": hybrid_runs, "rerank": rerank_runs}
    (PROCESSED_DIR / "runs.json").write_text(json.dumps(
        {m: {str(q): [int(p) for p in r] for q, r in run.items()} for m, run in runs.items()}))
    rows = []
    for split, ids in (("dev", dev), ("test", test)):
        for m, run in runs.items():
            rows.append({"split": split, "method": m, "label": LABELS[m],
                         **evaluate_run(sub(run, ids), qrels), "latency_ms": latency_ms[m]})
    results = pd.DataFrame(rows)
    results.to_csv(REPORTS_DIR / "retrieval_results.csv", index=False)
    pd.DataFrame(tuning).to_csv(REPORTS_DIR / "tuning_dev.csv", index=False)

    per_q = queries[["query_id", "query", "query_class", "split"]].copy()
    for m, run in runs.items():
        per_q[m] = [ndcg_at_k(run[q], qrels[q], 10) for q in per_q.query_id]
    per_q.to_csv(REPORTS_DIR / "per_query_ndcg.csv", index=False)

    tuned = {"dense_weight": best_w, "rerank_depth": best_d}
    (REPORTS_DIR / "tuned.json").write_text(json.dumps(tuned, indent=2))

    _figures(results, per_q, tuning)
    show = results[results.split == "test"].set_index("label")
    print("\nTEST queries:")
    print(show[["NDCG@10", "Recall@10", "Recall@50", "MRR", "latency_ms"]].round(3).to_string())
    print(f"\ndone in {time.time() - t0:.0f}s")


def _figures(results, per_q, tuning):
    test = results[results.split == "test"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(test))
    for i, (metric, color) in enumerate([("NDCG@10", "#3B6FB6"), ("Recall@10", "#7FA7D9"), ("MRR", "#E0913A")]):
        bars = ax.bar(x + (i - 1) * 0.26, test[metric], 0.26, label=metric, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, test["label"])
    ax.set_ylim(0, 1)
    ax.set_title("Retrieval quality on held-out WANDS test queries (human labels)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retrieval_comparison.png", dpi=150)
    plt.close(fig)

    t = per_q[per_q.split == "test"]
    diff = (t["rerank"] - t["bm25"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(np.arange(len(diff)), diff, width=1.0,
           color=np.where(diff > 0, "#3B6FB6", np.where(diff < 0, "#C8553D", "#BBBBBB")))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("test queries, sorted")
    ax.set_ylabel("NDCG@10 change vs BM25")
    ax.set_title(f"Hybrid + rerank vs BM25: better on {(diff > 0).sum()}, worse on {(diff < 0).sum()}, "
                 f"same on {(diff == 0).sum()} queries")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_query_change.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
