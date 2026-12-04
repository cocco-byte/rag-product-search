"""
Answer a shopper's question from retrieved products, with citations that can be checked.

  retrieve (hybrid + rerank)  ->  Claude writes a short answer citing product ids
                              ->  programmatic checks: every cited id was retrieved,
                                  every number in the answer appears in a cited product
                              ->  optional LLM judge: is each claim supported by the context?

Without Claude credentials the same interface returns an extractive answer built directly from
the top products, so the app, tests and evaluation all run offline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel, Field

from src.config import ANSWER_CONTEXT_PRODUCTS, LLM_MODEL

FALLBACK_BETA = "server-side-fallback-2026-07-01"


# ---------- structured outputs ----------------------------------------------------------------
class Citation(BaseModel):
    product_id: int = Field(description="id of a product from the context")
    reason: str = Field(description="one short phrase: why this product fits the question")


class ProductAnswer(BaseModel):
    answer: str = Field(description="2-4 sentences answering the shopper, citing products as [id]")
    citations: list[Citation] = Field(description="products recommended, best first, at most 4")
    no_good_match: bool = Field(description="true if none of the products really fits the question")


class ClaimCheck(BaseModel):
    claim: str
    supported: bool = Field(description="true only if the product context states this")


class Judgment(BaseModel):
    claims: list[ClaimCheck]


@dataclass
class RagResult:
    query: str
    answer: str
    cited_ids: list[int]
    retrieved_ids: list[int]
    mode: str                                  # "claude" or "extractive"
    no_good_match: bool = False
    checks: dict = field(default_factory=dict)
    note: str = ""


# ---------- context ---------------------------------------------------------------------------
def product_card(row) -> str:
    rating = (f"{row.average_rating:.1f}/5 from {row.review_count} reviews"
              if pd.notna(row.average_rating) and row.review_count else "no reviews")
    desc = row.product_description[:350] + ("…" if len(row.product_description) > 350 else "")
    return (f"[{row.product_id}] {row.product_name}\n  type: {row.product_class}\n"
            f"  attributes: {row.features or 'n/a'}\n  rating: {rating}\n  description: {desc}")


def build_context(products: pd.DataFrame, ids: list[int]) -> str:
    rows = products.loc[ids]
    return "\n\n".join(product_card(r) for r in rows.itertuples())


SYSTEM = """You are a shopping assistant for a home-goods store. Answer only from the product \
context you are given. Recommend at most 4 products that genuinely fit, best first, and cite each \
as [product_id] in the answer. State attributes (size, colour, material, rating) only if the \
context lists them. If nothing fits, say so plainly and set no_good_match."""


# ---------- checks that need no LLM -----------------------------------------------------------
_NUM = re.compile(r"\d+(?:\.\d+)?")


def citation_validity(cited: list[int], retrieved: list[int]) -> float:
    """Share of cited products that were actually in the retrieved context (1.0 = no invented ids)."""
    return 1.0 if not cited else sum(c in set(retrieved) for c in cited) / len(cited)


def numeric_grounding(answer: str, cited_text: str) -> float:
    """Share of numbers in the answer (sizes, ratings, counts) that appear in the cited products."""
    text = re.sub(r"\[\d+\]", " ", answer)                    # ignore the [id] citations themselves
    nums = _NUM.findall(text)
    if not nums:
        return 1.0
    have = set(_NUM.findall(cited_text))
    return sum(n in have or n.rstrip("0").rstrip(".") in have for n in nums) / len(nums)


# ---------- generation ------------------------------------------------------------------------
def get_client():
    """Zero-arg client: picks up `ant auth login` or ANTHROPIC_API_KEY. None if neither is set."""
    try:
        import anthropic
        return anthropic.Anthropic()
    except Exception:  # noqa: BLE001  (missing package or no credentials)
        return None


def _call(client, output_format, system: str, user: str, max_tokens: int = 2000):
    """One structured call with server-side refusal fallback enabled. Returns (parsed, note)."""
    import anthropic
    try:
        resp = client.beta.messages.parse(
            model=LLM_MODEL, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
            output_format=output_format,
            output_config={"effort": "low"},             # short grounded answers need little thinking
            betas=[FALLBACK_BETA], fallbacks="default",
        )
    except TypeError as e:                                  # SDK found no credentials at all
        if "authentication" not in str(e).lower():
            raise
        return None, ("No Claude credentials found (run `ant auth login` or set ANTHROPIC_API_KEY); "
                      "showing the extractive answer.")
    except anthropic.AuthenticationError:
        return None, "Claude credentials were rejected; showing the extractive answer."
    except anthropic.RateLimitError:
        return None, "Claude is rate limited; showing the extractive answer."
    except anthropic.APIStatusError as e:
        return None, f"Claude API error {e.status_code}; showing the extractive answer."
    except anthropic.APIConnectionError:
        return None, "Could not reach the Claude API; showing the extractive answer."
    if resp.stop_reason == "refusal":
        return None, "The request was declined; showing the extractive answer."
    if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
        return None, "The answer was cut off; showing the extractive answer."
    return resp.parsed_output, ""


def extractive_answer(query: str, products: pd.DataFrame, ids: list[int], n: int = 3) -> tuple[str, list[int]]:
    """Offline answer: the top reranked products with their key attributes, no generation."""
    picks = ids[:n]
    if not picks:
        return f"No products matched “{query}”.", []
    lines = []
    for r in products.loc[picks].itertuples():
        attrs = "; ".join(r.features.split("; ")[:3]) if r.features else r.product_class
        rating = f", rated {r.average_rating:.1f}/5" if pd.notna(r.average_rating) and r.review_count else ""
        lines.append(f"{r.product_name} [{r.product_id}] ({attrs}{rating})")
    return f"Top matches for “{query}”: " + "; ".join(lines) + ".", picks


def answer(query: str, engine, client=None, method: str = "rerank", n_context: int = ANSWER_CONTEXT_PRODUCTS,
           **search_kw) -> RagResult:
    products = engine.products
    ids = [int(i) for i in engine.search(query, method=method, k=n_context, **search_kw)]
    note = ""
    if client is not None:
        user = f"Shopper question: {query}\n\nProduct context:\n\n{build_context(products, ids)}"
        parsed, note = _call(client, ProductAnswer, SYSTEM, user)
        if parsed is not None:
            cited = [c.product_id for c in parsed.citations]
            res = RagResult(query, parsed.answer, cited, ids, "claude", parsed.no_good_match)
            return _with_checks(res, products)
    text, cited = extractive_answer(query, products, ids)
    return _with_checks(RagResult(query, text, cited, ids, "extractive", note=note), products)


def _with_checks(res: RagResult, products: pd.DataFrame) -> RagResult:
    valid = [c for c in res.cited_ids if c in set(res.retrieved_ids)]
    cited_text = " ".join(product_card(r) for r in products.loc[valid].itertuples()) if valid else ""
    res.checks = {"citation_validity": citation_validity(res.cited_ids, res.retrieved_ids),
                  "numeric_grounding": numeric_grounding(res.answer, cited_text)}
    return res


JUDGE_SYSTEM = """You check a shopping assistant's answer against the product context it was given. \
Split the answer into its factual claims about products (one per attribute or recommendation) and \
mark each supported only if the context states it. Recommendations that a product 'fits' are \
supported if the product's attributes plausibly match the question."""


def judge_faithfulness(client, res: RagResult, products: pd.DataFrame) -> float | None:
    """LLM judge: share of the answer's claims supported by the retrieved context. Needs credentials."""
    if client is None or res.mode != "claude":
        return None
    user = (f"Question: {res.query}\n\nAnswer:\n{res.answer}\n\n"
            f"Product context:\n\n{build_context(products, res.retrieved_ids)}")
    parsed, _ = _call(client, Judgment, JUDGE_SYSTEM, user)
    if parsed is None or not parsed.claims:
        return None
    return sum(c.supported for c in parsed.claims) / len(parsed.claims)
