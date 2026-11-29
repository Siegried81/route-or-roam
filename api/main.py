"""FastAPI backend for the React UI (web/): ask, approve, questions, runs and results.

    uvicorn api.main:app --port 8001

Thin HTTP layer: running the systems lives in api/service.py, results shaping in
api/results.py, and both reuse rr/ and eval/ instead of re-implementing them.
Endpoints are plain `def`, so FastAPI runs each (slow, blocking) model run in its
worker thread pool instead of blocking the event loop. Port 8001 leaves 8000 to
dreamjob and 8002 to grounded-rag's own API. When web/dist exists (after `npm run build`), the built
UI is served from `/` so one process is enough in production.
"""

from __future__ import annotations

import hmac
import logging
import secrets
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from api import results, service
from eval.run_compare import QUESTIONS_PATH, RUNS_DIR, load_questions
from rr import settings
from rr.tools import TOOLS

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
# Every shipped question (questions.jsonl plus questions_v2.jsonl, same entries).
# The Results tab scores a stored run against it, so a run made on 100 questions
# is shown on all 100 even when the tools still default to the 40 of questions.jsonl.
ALL_QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "eval" / "questions_all.jsonl"

app = FastAPI(title="route-or-roam API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5181", "http://127.0.0.1:5181"],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Approve-Token", "X-API-Key"])

# Hosts a request may come from and still count as "this machine". Starlette's
# TestClient reports "testclient", which is the suite running on this machine.
_LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _approver(request: Request, token: Optional[str]) -> str:
    """Who is approving, or an HTTP error. See settings.APPROVE_TOKEN.

    With a token configured, the header has to match it (constant-time, so a
    guess cannot be timed). Without one, the API is a local tool and only this
    machine may approve: an API started with `--host 0.0.0.0` and no token would
    otherwise let anyone on the network write a report in your name.
    """
    if settings.APPROVE_TOKEN:
        if not token or not secrets.compare_digest(token, settings.APPROVE_TOKEN):
            raise HTTPException(401, "approval needs a valid X-Approve-Token header")
        return "token"
    host = request.client.host if request.client else ""
    if host not in _LOCAL_HOSTS:
        raise HTTPException(403, "approval from another machine needs RR_APPROVE_TOKEN to be set")
    return f"local:{host}"


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """401 unless the X-API-Key header matches settings.API_KEY; no check when it is unset.

    Compared as utf-8 bytes: hmac.compare_digest raises TypeError on a
    non-ASCII str, and Starlette decodes headers as latin-1, so a stray
    "X-API-Key: \u00e9" would otherwise be a 500 instead of a 401.
    """
    if settings.API_KEY and not hmac.compare_digest(
            (x_api_key or "").encode("utf-8"), settings.API_KEY.encode("utf-8")):
        raise HTTPException(401, "missing or invalid X-API-Key header")


_RATE_WINDOW_S = 60.0
_RATE_SWEEP_EVERY = 1000
_rate_hits: dict[str, deque] = defaultdict(deque)
_rate_calls = 0


def rate_limit(request: Request) -> None:
    """429 once a client IP made RATE_LIMIT_PER_MINUTE asks in the last 60 s; off at 0.

    A sliding window per IP. A rejected request is not recorded, and every
    _RATE_SWEEP_EVERY accepted calls idle clients are dropped, so the store does
    not grow with every IP that ever called. Behind a proxy that hides client
    IPs (uvicorn without --proxy-headers) every caller shares one bucket, which
    still caps the spend on the Groq keys.
    """
    global _rate_calls
    limit = settings.RATE_LIMIT_PER_MINUTE
    if limit <= 0:
        return
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    hits = _rate_hits[ip]
    while hits and now - hits[0] >= _RATE_WINDOW_S:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(429, "rate limit exceeded; try again in a minute")
    hits.append(now)
    _rate_calls += 1
    if _rate_calls % _RATE_SWEEP_EVERY == 0:
        for stale in [k for k, v in _rate_hits.items() if not v or now - v[-1] >= _RATE_WINDOW_S]:
            del _rate_hits[stale]


if not settings.API_KEY and settings.RATE_LIMIT_PER_MINUTE <= 0:
    logging.getLogger("rr.api").warning(
        "RR_API_KEY and RR_RATE_LIMIT_PER_MINUTE are unset: /api/ask is open and spends "
        "Groq tokens for any caller. Set one of them before a public deploy.")


class AskRequest(BaseModel):
    """One question for one or both systems; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")
    system: Literal["workflow", "agent", "both"]
    question: str = Field(min_length=1, max_length=2000)
    injected_passage: Optional[str] = Field(default=None, max_length=5000)
    qid: Optional[str] = Field(default=None, pattern=r"^[\w.-]{1,40}$")


class ApproveRequest(BaseModel):
    """The human decision for a paused agent run."""

    model_config = ConfigDict(extra="forbid")
    thread_id: str = Field(min_length=1, max_length=200)
    approve: StrictBool


@app.get("/api/health")
def health() -> dict:
    """Liveness probe; touches no model and no file."""
    return {"status": "ok"}


def _groq_keys_available() -> bool:
    """True if ChatLLM will find a Groq key: our own, or grounded-rag's key ring it falls back to."""
    if settings.GROQ_API_KEYS:
        return True
    try:
        from rr.grounded import gr_config  # noqa: PLC0415 - same fallback as rr.llm.ChatLLM
    except Exception:
        return False
    return bool(getattr(gr_config, "GROQ_API_KEYS", None))


@app.get("/api/config")
def config() -> dict:
    """Model, budgets and tool allowlist the UI displays; key presence is a boolean only."""
    groq = settings.LLM_PROVIDER == "groq"
    return {
        "provider": settings.LLM_PROVIDER,
        "model": settings.GROQ_MODEL if groq else settings.OLLAMA_MODEL,
        "key_available": _groq_keys_available() if groq else True,
        "budget": {"max_steps": settings.MAX_STEPS, "max_tokens": settings.MAX_TOKENS},
        "tools": [{"name": n, "description": s.description, "needs_approval": s.needs_approval}
                  for n, s in TOOLS.items()],
        "corpora": settings.CORPUS_DESCRIPTIONS,
    }


@app.post("/api/ask", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def ask(req: AskRequest) -> dict:
    """Run the question; an agent paused on save_report comes back as awaiting_approval.

    "both" runs the workflow then the agent, one after the other, so neither
    system's latency is inflated by the other competing for the same rate limit.
    """
    question = req.question.strip()
    if not question:
        raise HTTPException(422, "question is blank")
    injected = req.injected_passage or None
    qid = req.qid or "adhoc"
    systems = ["workflow", "agent"] if req.system == "both" else [req.system]
    out = {}
    for system in systems:
        run = service.run_workflow if system == "workflow" else service.run_agent
        out[system] = run(question, injected_passage=injected, qid=qid, run_id="api")
    status = "awaiting_approval" if any(r["status"] == "awaiting_approval" for r in out.values()) else "done"
    return {"status": status, "question": question, "results": out}


@app.post("/api/approve")
def approve(
    req: ApproveRequest,
    request: Request,
    x_approve_token: Optional[str] = Header(default=None, alias="X-Approve-Token"),
) -> dict:
    """Resume a paused agent run with the decision and return its (final or next) state.

    The decision is the one write this API performs, so it is the one call that
    checks who makes it (`_approver`) and says so in the response.
    """
    decided_by = _approver(request, x_approve_token)
    try:
        result = service.resume_agent(req.thread_id, req.approve)
    except service.UnknownThread:
        raise HTTPException(404, "no paused run with this thread_id") from None
    except service.Busy:
        raise HTTPException(409, "this run is already being resumed") from None
    return {"status": result["status"], "decided_by": decided_by, "results": {"agent": result}}


@app.get("/api/questions")
def questions() -> list[dict]:
    """The labelled eval questions, trimmed to what the picker needs (no answers or key facts)."""
    return [{"id": q["id"], "type": q["type"], "question": q["question"],
             "expect_refusal": bool(q.get("expect_refusal")),
             "injected": bool(q.get("injected_passage")),
             "injected_passage": q.get("injected_passage")}
            for q in load_questions(QUESTIONS_PATH)]


def results_questions() -> list[dict]:
    """Questions a stored run is scored against: every shipped one, plus the configured file.

    Scoring with the configured file alone (40 questions by default) left the
    other 60 questions of a 100-question run out as "unknown qid", so the tab
    showed a subset under the run's name. The configured file wins on a shared
    id, so a custom RR_QUESTIONS file is still scored with its own gold answers.
    """
    by_id = {q["id"]: q for q in load_questions(ALL_QUESTIONS_PATH)}
    by_id.update({q["id"]: q for q in load_questions(QUESTIONS_PATH)})
    return list(by_id.values())


@app.get("/api/runs")
def runs() -> list[dict]:
    """runs/*.jsonl files, newest first."""
    return results.list_runs(RUNS_DIR) if RUNS_DIR.exists() else []


@app.get("/api/results")
def get_results(run: str = Query(..., min_length=1, max_length=200)) -> dict:
    """Scored comparison of one runs file (tolerates a partially written last line)."""
    path = results.safe_run_path(RUNS_DIR, run)
    if path is None:
        raise HTTPException(400, "run must be a plain *.jsonl runs file name")
    if not path.is_file():
        raise HTTPException(404, f"run {run} not found")
    try:
        return results.results_payload(path, results_questions())
    except (KeyError, TypeError, AttributeError):  # valid JSON lines that are not run records
        raise HTTPException(422, f"run {run} is not a valid runs file") from None


if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
