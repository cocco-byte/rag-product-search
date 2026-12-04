"""
WANDS (Wayfair ANnotation DataSet): 42,994 real Wayfair products, 480 real customer search
queries and 233K human relevance judgments (Exact / Partial / Irrelevant).

Builds three text views of each product, one per retriever:
  search_text  name + class + category + features + description   (BM25: more words, more hooks)
  embed_text   name + class + category + key features, short       (bi-encoder: 192-token budget)
  rerank_text  name + class + key features + start of description  (cross-encoder: 256 tokens)
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd

from src.config import DEV_SHARE, GAIN, PROCESSED_DIR, RAW_DIR


def _clean(s) -> str:
    if not isinstance(s, str):
        return ""
    s = re.sub(r"\s+([,.;:!?’'])", r"\1", s)       # WANDS text is tokenised: "word , word"
    return re.sub(r"\s+", " ", s).strip()


# Shopper-facing attributes, in priority order. The other ~400 WANDS keys are mostly compliance,
# warranty and packaging fields ("tscatitlevicompliantformaldehydeemissions") that add noise.
SHOPPER_KEYS = {
    "color": "color", "basecolor": "base color", "topcolor": "top color", "upholsterycolor": "upholstery color",
    "primarymaterial": "material", "material": "material", "framematerial": "frame material",
    "upholsterymaterial": "upholstery material", "basematerial": "base material", "dswoodtone": "wood tone",
    "style": "style", "dsprimaryproductstyle": "style", "producttype": "type", "shape": "shape",
    "pattern": "pattern", "finish": "finish", "piecesincluded": "pieces", "drawers": "drawers",
    "outdooruse": "outdoor use", "holidayoccasion": "occasion", "upholstered": "upholstered",
    "overallwidth-sidetoside": "width in", "overallheight-toptobottom": "height in",
    "overalldepth-fronttoback": "depth in",
}


def _features(raw, limit: int | None = None) -> str:
    """'color:white|primarymaterial:oak|...' -> 'color: white; material: oak' (shopper keys only)."""
    if not isinstance(raw, str):
        return ""
    found = {}
    for part in raw.split("|"):
        if ":" not in part:
            continue
        key, val = (x.strip() for x in part.split(":", 1))
        name = SHOPPER_KEYS.get(key)
        if not name or not val or val.lower() in {"n/a", "na"} or name in found:
            continue
        if val.lower() in {"no", "yes"}:
            if val.lower() == "no":
                continue
            val = "yes"
        found[name] = (list(SHOPPER_KEYS).index(key), val)
    items = sorted(found.items(), key=lambda kv: kv[1][0])[:limit]
    return "; ".join(f"{name}: {val}" for name, (_, val) in items)


def load_products() -> pd.DataFrame:
    cache = PROCESSED_DIR / "products.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(RAW_DIR / "product.csv", sep="\t")
    df = df.rename(columns={"category hierarchy": "category"})
    for c in ("product_name", "product_class", "category", "product_description"):
        df[c] = df[c].map(_clean)
    df["features"] = df["product_features"].map(_features)
    short_feats = df["product_features"].map(lambda r: _features(r, limit=8))
    leaf = df["category"].str.split(" / ").str[-1].fillna("")
    df["search_text"] = (df["product_name"] + ". " + df["product_class"] + ". " + df["category"] + ". "
                         + df["features"] + ". " + df["product_description"])
    df["embed_text"] = (df["product_name"] + ". " + df["product_class"] + " (" + leaf + "). " + short_feats)
    df["rerank_text"] = (df["product_name"] + ". " + df["product_class"] + ". " + short_feats + ". "
                         + df["product_description"].str.slice(0, 300))
    df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce")
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce").fillna(0).astype(int)
    keep = ["product_id", "product_name", "product_class", "category", "product_description", "features",
            "average_rating", "review_count", "search_text", "embed_text", "rerank_text"]
    df = df[keep].reset_index(drop=True)
    df.to_parquet(cache, index=False)
    return df


def load_queries() -> pd.DataFrame:
    q = pd.read_csv(RAW_DIR / "query.csv", sep="\t")
    # deterministic split by hashing the query id: half for tuning (dev), half for reporting (test)
    bucket = q["query_id"].map(lambda i: int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 1000 / 1000)
    q["split"] = (bucket < DEV_SHARE).map({True: "dev", False: "test"})
    return q


def load_qrels() -> dict:
    """query_id -> {product_id: gain}"""
    lab = pd.read_csv(RAW_DIR / "label.csv", sep="\t")
    lab["gain"] = lab["label"].map(GAIN).astype(int)
    return {qid: dict(zip(g["product_id"], g["gain"])) for qid, g in lab.groupby("query_id")}
