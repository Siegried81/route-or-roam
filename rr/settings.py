"""All tunables and paths for route-or-roam, read from the environment once.

Keeping the budget limits and provider settings in one module means the two
systems cannot silently run under different limits: both import them from here.
The .env file is loaded but never printed; only the variable names appear in
code and in .env.example.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# grounded-rag is reused in place (imported, never copied); see rr/grounded.py.
# A relative path counts from this repository's root, so one .env works from
# any working directory (an absolute path is kept as is).
GROUNDED_RAG_PATH = (ROOT / os.getenv("GROUNDED_RAG_PATH", "../grounded-rag")).resolve()
# Where a missing checkout comes from when RR_FETCH_GROUNDED_RAG=1: the GitHub
# archive of a branch, tag or commit sha. A platform that clones only this
# repository (Streamlit Community Cloud) has no sibling folder and no git
# step, so rr/grounded.py downloads and unpacks it on first import. Off by
# default: on a workstation a wrong path is an error to see, not a download.
# The default ref is the commit CI tests and the image builds
# (tests/test_deploy_config.py keeps them equal): a branch would move under
# the deployed app and retrieve with code no run measured.
FETCH_GROUNDED_RAG = os.getenv("RR_FETCH_GROUNDED_RAG", "0") == "1"
GROUNDED_RAG_REPO = os.getenv("GROUNDED_RAG_REPO", "https://github.com/Siegried81/grounded-rag")
GROUNDED_RAG_REF = os.getenv("GROUNDED_RAG_REF", "3b2de9faa11963c770255e670e098a49fc2823fa")
# Build a corpus index on first use when it is missing. Same switch as
# docker/entrypoint.sh, which does it before the API starts; here it covers
# the Streamlit app, which has no entrypoint before it. Off by default for
# the same reason as the fetch: a missing index should be seen, not billed.
INGEST_ON_START = os.getenv("RR_INGEST_ON_START", "0") == "1"

REPORTS_DIR = ROOT / "reports"
RUNS_DIR = ROOT / "runs"
CHECKPOINT_DB = RUNS_DIR / "checkpoints.sqlite"

# The two corpora both systems may search; anything else is rejected by validation.
CORPORA = ("filings_sections", "ai_act_sections")
CORPUS_DESCRIPTIONS = {
    "filings_sections": "Apple FY2025 Form 10-K, split into sections (English).",
    "ai_act_sections": "EU AI Act, Regulation (EU) 2024/1689 as adopted, split into recitals, articles and annexes (English).",
}

# --- Tracing (LangSmith, optional) -------------------------------------------
# LangGraph traces every node by itself once both of these are set; there is no
# client to build here. Read through settings like everything else so the two
# systems cannot end up traced under different projects.
# Note what it costs: traces leave the machine. See rr/tracing.py.
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "route-or-roam")

# --- LLM ---------------------------------------------------------------------
# Who may approve a paused agent run through the API. Empty (the default) means
# the API is a local tool: only requests from this machine may approve. Set it
# before exposing the API beyond localhost; the UI then has to send it in the
# X-Approve-Token header. An approval is the one action here that writes a
# file, so it is the one that needs to know who clicked.
APPROVE_TOKEN = os.getenv("RR_APPROVE_TOKEN", "")
# /api/ask spends Groq tokens on every call. Both guards are off by default, as
# in local dev. RR_API_KEY makes callers send X-API-Key (for an API-only
# deploy: the bundled UI does not send one). RR_RATE_LIMIT_PER_MINUTE caps
# /api/ask per client IP over a sliding minute; 0 means no limit.
API_KEY = os.getenv("RR_API_KEY", "")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RR_RATE_LIMIT_PER_MINUTE", "0"))
LLM_PROVIDER = os.getenv("RR_LLM_PROVIDER", "groq")  # groq | ollama
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("RR_GROQ_MODEL", "openai/gpt-oss-20b")
# Up to five keys; the client moves to the next one when a key is rate-limited.
GROQ_API_KEYS = [
    k
    for k in (os.getenv("GROQ_API_KEY", ""), *(os.getenv(f"GROQ_API_KEY_{i}", "") for i in range(2, 6)))
    if k
]
OLLAMA_BASE_URL = os.getenv("RR_OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("RR_OLLAMA_MODEL", "llama3.2:3b")
LLM_TIMEOUT_S = 60
# Successful replies are cached on disk by an exact hash of the request
# (provider, model, messages, tools, options). Re-running an eval after an
# interruption then replays answered calls instead of spending free-tier quota.
# Turn it off (RR_LLM_CACHE=0) to measure run-to-run variance across repeats.
LLM_CACHE = os.getenv("RR_LLM_CACHE", "1") == "1"
LLM_CACHE_DIR = RUNS_DIR / "llm_cache"
# Models one evaluation batch runs on, comma-separated ("openai/gpt-oss-20b,
# openai/gpt-oss-120b", or "ollama:llama3.2:3b" for another provider); each
# gets its own runs file (eval/run_compare.py). Empty: the configured model
# only. Only the evaluation reads it; the app, API and CLI keep one model.
EVAL_MODELS = os.getenv("RR_EVAL_MODELS", "")

# --- Budget (identical for both systems) ---------------------------------------
MAX_STEPS = int(os.getenv("RR_MAX_STEPS", "8"))       # LLM calls per run
MAX_TOKENS = int(os.getenv("RR_MAX_TOKENS", "12000"))  # prompt + completion tokens per run
SEARCH_K = 4
# Most passages one search may return, for either system (rr/tools.py caps any
# larger k to it). The agent chooses its own k and asks for 10 almost every
# time, so this cap is its real retrieval depth: 8 by default, as in every
# published run. RR_MAX_SEARCH_K=4 gives the agent the workflow's depth, so a
# run compares the two architectures and not two retrieval depths.
MAX_SEARCH_K = int(os.getenv("RR_MAX_SEARCH_K", "8"))
if MAX_SEARCH_K < 1:
    raise ValueError(f"RR_MAX_SEARCH_K must be at least 1, got {MAX_SEARCH_K}")
# Passages per workflow search. The workflow stays at 4 so its fixed calls fit
# the token budget; a value above MAX_SEARCH_K is capped to it.
WORKFLOW_SEARCH_K = int(os.getenv("RR_WORKFLOW_SEARCH_K", str(SEARCH_K)))
