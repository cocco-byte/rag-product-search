"""
Ranking metrics with graded relevance.

  NDCG@k  : rewards putting highly relevant products near the top
            (gain Exact = 2, Partial = 1), normalised by the best possible order.
  Recall@k: share of a query's Exact matches that appear in the top k.
  MRR     : 1 / rank of the first Exact match (how far a shopper scrolls).

Recall and MRR skip queries that have no Exact product at all (101 of 480 in WANDS).

Products without a human label are counted as not relevant, the standard
(conservative) convention for pooled relevance judgments.
"""
from __future__ import annotations

import numpy as np


def dcg(gains) -> float:
    g = np.asarray(gains, dtype=float)
    return float(np.sum((2 ** g - 1) / np.log2(np.arange(2, len(g) + 2))))


def ndcg_at_k(ranked_ids, judgments: dict, k: int = 10) -> float:
    gains = [judgments.get(pid, 0) for pid in list(ranked_ids)[:k]]
    ideal = sorted(judgments.values(), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best > 0 else np.nan


def recall_at_k(ranked_ids, judgments: dict, k: int = 10, min_gain: int = 2) -> float:
    relevant = {pid for pid, g in judgments.items() if g >= min_gain}
    if not relevant:
        return np.nan
    return len(relevant & set(list(ranked_ids)[:k])) / len(relevant)


def mrr(ranked_ids, judgments: dict, min_gain: int = 2) -> float:
    if not any(g >= min_gain for g in judgments.values()):
        return np.nan              # no Exact product exists for this query: undefined, not zero
    for rank, pid in enumerate(ranked_ids, start=1):
        if judgments.get(pid, 0) >= min_gain:
            return 1.0 / rank
    return 0.0


def evaluate_run(run: dict, qrels: dict, ks=(10,), recall_ks=(10, 50)) -> dict:
    """run: query_id -> ranked product ids. qrels: query_id -> {product_id: gain}."""
    out = {}
    qids = [q for q in run if q in qrels]
    for k in ks:
        out[f"NDCG@{k}"] = float(np.nanmean([ndcg_at_k(run[q], qrels[q], k) for q in qids]))
    for k in recall_ks:
        out[f"Recall@{k}"] = float(np.nanmean([recall_at_k(run[q], qrels[q], k) for q in qids]))
    out["MRR"] = float(np.nanmean([mrr(run[q], qrels[q]) for q in qids]))
    out["queries"] = len(qids)
    return out
