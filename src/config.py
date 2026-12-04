"""Project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"                    # 33M params, runs on CPU
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention
EMBED_MAX_TOKENS = 192
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"     # 22M params, CPU-friendly
RERANK_DEPTH = 50                                          # rerank the top-N hybrid candidates
RRF_K = 60                                                 # reciprocal rank fusion constant

LLM_MODEL = "claude-opus-5-5"
ANSWER_CONTEXT_PRODUCTS = 8                                 # products shown to the LLM per question

# WANDS graded relevance: Exact = 2, Partial = 1, Irrelevant = 0 (as in the WANDS paper)
GAIN = {"Exact": 2, "Partial": 1, "Irrelevant": 0}
DEV_SHARE = 0.5                                             # half the queries tune, half report

for d in (PROCESSED_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
