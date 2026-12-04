"""Streamlit demo: search the WANDS catalog four ways and get a cited answer.

    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import REPORTS_DIR  # noqa: E402
from src.data import load_products, load_qrels, load_queries  # noqa: E402
from src.metrics import ndcg_at_k  # noqa: E402
from src.rag import answer, get_client  # noqa: E402
from src.retrievers import SearchEngine  # noqa: E402

st.set_page_config(page_title="Product search with RAG", layout="wide")

METHODS = {"Hybrid + cross-encoder rerank": "rerank", "Hybrid (RRF)": "hybrid",
           "Dense (bge-small)": "dense", "BM25 (keyword)": "bm25"}
LABEL_NAME = {2: "Exact", 1: "Partial", 0: "Irrelevant"}


@st.cache_resource(show_spinner="Loading 43K products and models…")
def resources():
    products = load_products()
    return SearchEngine(products), load_queries(), load_qrels()


def tuned():
    f = REPORTS_DIR / "tuned.json"
    return json.loads(f.read_text()) if f.exists() else {"dense_weight": 1.0, "rerank_depth": 50}


engine, queries, qrels = resources()
params = tuned()
client = get_client()

st.title("Product search + cited answers")
st.caption("43K real Wayfair products (WANDS). BM25 + bge-small embeddings fused with RRF, reranked by a "
           "cross-encoder, then answered with citations.")

tab_search, tab_results = st.tabs(["Search", "Evaluation"])

with tab_search:
    left, right = st.columns([3, 1])
    examples = queries.sort_values("query_id")["query"].tolist()
    pick = right.selectbox("Or pick a real customer query", ["—"] + examples)
    query = left.text_input("What are you looking for?",
                            value="" if pick == "—" else pick, placeholder="e.g. mid century walnut nightstand")
    method_label = right.radio("Retriever", list(METHODS), index=0)
    method = METHODS[method_label]

    if query:
        res = answer(query, engine, client, method=method,
                     dense_weight=params["dense_weight"], depth=params["rerank_depth"])
        st.subheader("Answer")
        st.write(res.answer)
        if res.note:
            st.info(res.note)
        mode = "Claude" if res.mode == "claude" else "extractive (no Claude credentials)"
        c1, c2, c3 = st.columns(3)
        c1.metric("Answer mode", mode)
        c2.metric("Citation validity", f"{res.checks['citation_validity']:.0%}")
        c3.metric("Numbers grounded", f"{res.checks['numeric_grounding']:.0%}")

        judged = {}
        match = queries[queries["query"].str.lower() == query.strip().lower()]
        if len(match) and int(match.query_id.iloc[0]) in qrels:
            judged = qrels[int(match.query_id.iloc[0])]
            st.caption(f"This is a labelled WANDS query: NDCG@10 for this list = "
                       f"{ndcg_at_k(res.retrieved_ids, judged, 10):.3f}")

        st.subheader("Retrieved products")
        rows = engine.products.loc[res.retrieved_ids]
        table = pd.DataFrame({
            "id": rows.product_id, "product": rows.product_name, "type": rows.product_class,
            "attributes": rows.features.str.slice(0, 90),
            "rating": rows.average_rating.round(1),
            "cited": rows.product_id.isin(res.cited_ids).map({True: "✓", False: ""}),
        })
        if judged:
            table["human label"] = [LABEL_NAME.get(judged.get(i), "unlabelled") for i in rows.product_id]
        st.dataframe(table, hide_index=True, width="stretch")

with tab_results:
    f = REPORTS_DIR / "retrieval_results.csv"
    if not f.exists():
        st.warning("Run `python -m src.evaluate` first.")
    else:
        res = pd.read_csv(f)
        test = res[res.split == "test"].set_index("label")
        st.subheader(f"Held-out test queries ({int(test['queries'].iloc[0])}), human relevance labels")
        st.dataframe(test[["NDCG@10", "Recall@10", "Recall@50", "MRR", "latency_ms"]].round(3),
                     width="stretch")
        fig = REPORTS_DIR / "figures"
        for name in ("retrieval_comparison.png", "per_query_change.png"):
            if (fig / name).exists():
                st.image(str(fig / name))
        for mode in ("claude", "extractive"):
            j = REPORTS_DIR / f"answer_eval_{mode}.json"
            if j.exists():
                st.subheader(f"Answer quality ({mode})")
                st.json(json.loads(j.read_text()))
