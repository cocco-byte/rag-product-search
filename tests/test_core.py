import math

import pandas as pd
import pytest

from src.data import _features, load_queries
from src.metrics import evaluate_run, mrr, ndcg_at_k, recall_at_k
from src.rag import citation_validity, extractive_answer, numeric_grounding
from src.retrievers import rrf_fuse


# ---------- metrics -------------------------------------------------------------------------
def test_ndcg_perfect_order_is_one_and_worse_order_is_lower():
    judged = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], judged, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "b", "a"], judged, 3) < ndcg_at_k(["b", "a", "c"], judged, 3) < 1.0


def test_unlabelled_products_count_as_irrelevant():
    judged = {"a": 2}
    assert ndcg_at_k(["x", "a"], judged, 2) == pytest.approx(1 / math.log2(3))


def test_ndcg_undefined_when_no_relevant_labels():
    assert math.isnan(ndcg_at_k(["a"], {"a": 0}, 10))


def test_recall_and_mrr_use_exact_matches_only():
    judged = {"a": 1, "b": 2, "c": 2}
    assert recall_at_k(["a", "b", "x"], judged, 3) == pytest.approx(0.5)
    assert mrr(["a", "x", "b"], judged) == pytest.approx(1 / 3)


def test_evaluate_run_skips_queries_without_labels():
    out = evaluate_run({1: ["a"], 2: ["b"]}, {1: {"a": 2}})
    assert out["queries"] == 1 and out["NDCG@10"] == pytest.approx(1.0)


# ---------- fusion --------------------------------------------------------------------------
def test_rrf_rewards_agreement_between_retrievers():
    fused = rrf_fuse([["a", "b", "c"], ["b", "c", "a"]])
    assert fused[0] == "b"


def test_rrf_weight_shifts_towards_weighted_list():
    lex, sem = ["a", "b"], ["b", "a"]
    assert rrf_fuse([lex, sem], weights=[1, 3])[0] == "b"
    assert rrf_fuse([lex, sem], weights=[3, 1])[0] == "a"


# ---------- data ----------------------------------------------------------------------------
def test_features_keep_shopper_attributes_and_drop_compliance_noise():
    raw = "tscatitlevicompliantformaldehydeemissions:yes|color:white|primarymaterial:oak|upholstered:no"
    assert _features(raw) == "color: white; material: oak"


def test_query_split_is_deterministic_and_disjoint():
    a, b = load_queries(), load_queries()
    assert (a.split == b.split).all()
    assert set(a.split) == {"dev", "test"}


# ---------- answer checks -------------------------------------------------------------------
def test_citation_validity_flags_invented_ids():
    assert citation_validity([1, 2], [1, 2, 3]) == 1.0
    assert citation_validity([1, 99], [1, 2, 3]) == 0.5


def test_numeric_grounding_ignores_citation_ids_and_catches_made_up_numbers():
    ctx = "[7] oak desk width in: 48; rating: 4.5/5"
    assert numeric_grounding("The oak desk [7] is 48 inches wide, rated 4.5.", ctx) == 1.0
    assert numeric_grounding("The oak desk [7] is 60 inches wide.", ctx) == 0.0


def test_extractive_answer_cites_top_products():
    products = pd.DataFrame({
        "product_id": [5, 6], "product_name": ["blue sofa", "red chair"], "product_class": ["Sofas", "Chairs"],
        "features": ["color: blue", ""], "average_rating": [4.6, float("nan")], "review_count": [10, 0],
    }).set_index("product_id", drop=False)
    text, cited = extractive_answer("blue couch", products, [5, 6], n=1)
    assert cited == [5] and "[5]" in text and "4.6" in text


# ---------- Claude path (fake client, no network) ------------------------------------------
class _FakeMessages:
    def __init__(self, resp):
        self.resp, self.kwargs = resp, None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return self.resp


class _FakeClient:
    def __init__(self, resp):
        self.beta = type("B", (), {})()
        self.beta.messages = _FakeMessages(resp)


def _resp(parsed, stop="end_turn"):
    return type("R", (), {"parsed_output": parsed, "stop_reason": stop})()


def test_claude_call_requests_structured_output_with_fallbacks():
    from src.rag import ProductAnswer, _call
    out = ProductAnswer(answer="Try [5].", citations=[], no_good_match=False)
    client = _FakeClient(_resp(out))
    parsed, note = _call(client, ProductAnswer, "sys", "question")
    kw = client.beta.messages.kwargs
    assert parsed is out and note == ""
    assert kw["model"] == "claude-opus-5-5" and kw["output_format"] is ProductAnswer
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]


def test_refusal_falls_back_to_extractive():
    from src.rag import ProductAnswer, _call
    parsed, note = _call(_FakeClient(_resp(None, stop="refusal")), ProductAnswer, "sys", "q")
    assert parsed is None and "declined" in note


def test_mrr_undefined_when_query_has_no_exact_product():
    assert math.isnan(mrr(["a"], {"a": 1}))
