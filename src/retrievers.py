"""
Retrieval stack, simplest to most expensive:

  BM25         keyword match. Fast, exact on brand / model words, blind to synonyms
               ("couch" vs "sofa").
  Dense        bi-encoder embeddings (bge-small) + cosine similarity. Understands
               meaning, can miss exact attributes ("48 inch", "walnut").
  Hybrid       reciprocal rank fusion of BM25 and dense: each list votes 1/(k + rank).
               No score calibration needed, robust to the two scales differing.
  Rerank       a cross-encoder reads (query, product) together for the top-N hybrid
               candidates. Most accurate, most expensive, so only on a short list.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import (EMBED_MAX_TOKENS, EMBED_MODEL, EMBED_QUERY_PREFIX, PROCESSED_DIR,
                        RERANK_DEPTH, RERANK_MODEL, RRF_K)


class BM25Retriever:
    def __init__(self, ids, texts):
        import bm25s
        self.ids = np.asarray(ids)
        self.stemmer = None
        try:
            import Stemmer  # optional PyStemmer
            self.stemmer = Stemmer.Stemmer("english")
        except ImportError:
            pass
        tokens = bm25s.tokenize(list(texts), stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.index = bm25s.BM25()
        self.index.index(tokens, show_progress=False)

    def search(self, query: str, k: int = 100):
        import bm25s
        q = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, show_progress=False)
        if not q.vocab:      # query of only stopwords
            return [], np.array([])
        docs, scores = self.index.retrieve(q, k=min(k, len(self.ids)), show_progress=False)
        return list(self.ids[docs[0]]), scores[0]


class DenseRetriever:
    def __init__(self, ids, texts, cache: Path | None = PROCESSED_DIR / "product_embeddings.npy"):
        from sentence_transformers import SentenceTransformer
        self.ids = np.asarray(ids)
        self.model = SentenceTransformer(EMBED_MODEL, device="cpu")
        self.model.max_seq_length = EMBED_MAX_TOKENS
        if cache is not None and cache.exists():
            self.emb = np.load(cache)
            assert len(self.emb) == len(self.ids), "embedding cache is stale; delete it"
        else:
            self.emb = self.model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                         show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
            if cache is not None:
                np.save(cache, self.emb)

    def encode_queries(self, queries):
        return self.model.encode([EMBED_QUERY_PREFIX + q for q in queries], batch_size=64,
                                 normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def search(self, query: str, k: int = 100, q_emb=None):
        q = self.encode_queries([query])[0] if q_emb is None else q_emb
        scores = self.emb @ q
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return list(self.ids[top]), scores[top]


def rrf_fuse(rankings: list[list], k: int = RRF_K, weights=None, top: int = 100) -> list:
    """Reciprocal rank fusion: score(doc) = sum_i w_i / (k + rank_i(doc))."""
    weights = weights or [1.0] * len(rankings)
    score: dict = {}
    for w, ranking in zip(weights, rankings):
        for rank, pid in enumerate(ranking, start=1):
            score[pid] = score.get(pid, 0.0) + w / (k + rank)
    return [pid for pid, _ in sorted(score.items(), key=lambda kv: -kv[1])][:top]


class CrossEncoderReranker:
    def __init__(self, texts_by_id: dict):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(RERANK_MODEL, device="cpu", max_length=256)
        self.texts = texts_by_id

    def rerank(self, query: str, candidates: list, depth: int = RERANK_DEPTH) -> list:
        head, tail = candidates[:depth], candidates[depth:]
        if not head:
            return candidates
        scores = self.model.predict([(query, self.texts[pid]) for pid in head], batch_size=64,
                                    show_progress_bar=False)
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [head[i] for i in order] + tail


class SearchEngine:
    """All retrievers over one product catalog."""

    def __init__(self, products, with_reranker: bool = True):
        self.products = products.set_index("product_id", drop=False)
        ids, texts = products["product_id"].to_numpy(), products["search_text"].tolist()
        self.bm25 = BM25Retriever(ids, texts)
        self.dense = DenseRetriever(ids, products["embed_text"].tolist())
        self.reranker = CrossEncoderReranker(dict(zip(ids, products["rerank_text"]))) if with_reranker else None

    def search(self, query: str, method: str = "rerank", k: int = 10, dense_weight: float = 1.0,
               depth: int = RERANK_DEPTH, q_emb=None) -> list:
        if method == "bm25":
            return self.bm25.search(query, k)[0]
        if method == "dense":
            return self.dense.search(query, k, q_emb=q_emb)[0]
        lex = self.bm25.search(query, 100)[0]
        sem = self.dense.search(query, 100, q_emb=q_emb)[0]
        fused = rrf_fuse([lex, sem], weights=[1.0, dense_weight], top=100)
        if method == "hybrid":
            return fused[:k]
        if method == "rerank":
            return self.reranker.rerank(query, fused, depth)[:k]
        raise ValueError(method)
