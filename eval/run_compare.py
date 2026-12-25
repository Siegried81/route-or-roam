"""Run the workflow and the agent over the labelled questions, N repeats each.

Usage (from the project root):
    python -m eval.run_compare --run-id r1 [--repeats 3] [--systems workflow,agent]
                               [--type numeric] [--limit 5] [--sleep 2]
                               [--models openai/gpt-oss-20b,openai/gpt-oss-120b]
                               [--questions eval/questions_v2.jsonl]

Why it is built this way:
- Every (system, qid, repeat, run_id) gets a sha256 key. Keys already present in
  runs/<run_id>.jsonl are skipped, so re-running the same command after a rate
  limit or a crash resumes exactly where it stopped and never double-counts.
- An exception from ``answer_question`` is not a result: it goes to
  runs/dead_letter.jsonl and is NOT written to the runs file, so the next
  resume retries it. A record that comes back with its own ``error`` field is a
  result (the system failed gracefully) and is kept and scored as such, except
  a ``TransientLLMError`` (rate limit, 5xx or network failure that outlasted
  the backoff) or a ``SearchUnavailable`` (no answer while a corpus could
  not be searched): it says nothing about the system and would count against the
  one that makes more calls, so it is parked in the dead letter like an
  exception and retried on resume.
- Raw records are stored unscored; ``eval.report`` scores them against
  questions.jsonl, so a scoring fix never requires paying for a re-run.
- ``rr.run`` is imported lazily so this module (and its tests) load even when
  the systems package is unavailable.
- Before any call, the number of calls still to make and the worst-case LLM
  calls and tokens (calls x the per-run budget) are printed; ``--estimate``
  stops there. A batch on a free tier is bounded by that budget, so it is
  known before it starts, not discovered on the bill or the rate limit.
- Each record carries the provider, model and cache setting it ran with, so a
  results file says what produced it even after the defaults change.
- ``--workers N`` runs N calls at a time, each worker holding ONE Groq key, so
  parallel calls never share a per-key rate limit (N is capped at the number of
  keys). The latency stored in each record is still that call's own wall time,
  measured inside ``answer_question`` exactly as with one worker; only the
  batch finishes sooner. Records are appended under a lock, in completion
  order, which the idempotency keys make harmless.
- One runner per run id: ``run`` holds an OS lock on ``runs/<run_id>.lock``
  from the resume check to its last write, so a second launch with the same
  ``--run-id`` stops before any call instead of mixing its plan into the file.
  With ``--models`` the lock is per model file: a runner that takes a later
  model's file mid-launch stops this launch there, after the earlier models
  are written, and the error names them with any calls they left parked.
- ``--models`` (or ``RR_EVAL_MODELS``) runs the same batch once per model, one
  after the other, each into its own file
  ``runs/<run_id>--<provider>-<model>.jsonl`` with its own idempotency keys. A
  model is ``name`` (configured provider) or ``provider:name``
  (``ollama:llama3.2:3b``). Separate files keep every existing tool working
  per model unchanged (report, API, resume), and a model that stops half-way
  resumes on its own. Without the flag nothing changes: one file
  ``runs/<run_id>.jsonl`` with the configured model.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import queue
import re
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.jsonl"
#: Environment variable that points every eval tool at another questions file
#: (``eval/questions_v2.jsonl``, a 100-question union...). Unset, nothing changes.
QUESTIONS_ENV = "RR_QUESTIONS"


def questions_path_from_env() -> Path:
    """The questions file the tools default to: ``$RR_QUESTIONS`` if set, else questions.jsonl.

    An explicit ``--questions`` always wins over the variable. The path is kept
    as written (a relative one is read from the current folder), and provenance
    hashes whichever file was actually read.
    """
    value = os.environ.get(QUESTIONS_ENV, "").strip()
    return Path(value) if value else DEFAULT_QUESTIONS_PATH


QUESTIONS_PATH = questions_path_from_env()
RUNS_DIR = PROJECT_ROOT / "runs"
SYSTEMS = ("workflow", "agent")


def load_questions(path: Path = QUESTIONS_PATH, qtype: str | None = None, limit: int | None = None) -> list[dict]:
    """Read questions.jsonl, optionally keeping one type and the first ``limit`` items."""
    with Path(path).open(encoding="utf-8") as fh:
        questions = [json.loads(line) for line in fh if line.strip()]
    if qtype:
        questions = [q for q in questions if q["type"] == qtype]
    return questions[:limit] if limit else questions


#: Prefixes of a record's error that mean an outage, not an answer: a transient LLM
#: failure (``rr.common.llm_step``) and a broken search (``rr.common.SEARCH_ERROR_PREFIX``).
INFRA_ERROR_PREFIX = ("TransientLLMError", "SearchUnavailable")


def record_key(system: str, qid: str, repeat: int, run_id: str) -> str:
    """Stable idempotency key for one call; identical inputs always give the same key."""
    return hashlib.sha256(f"{system}|{qid}|{repeat}|{run_id}".encode("utf-8")).hexdigest()


def done_keys(runs_path: Path) -> set[str]:
    """Keys already written to a runs file (empty set if the file does not exist yet).

    A truncated last line (process killed mid-write) is ignored rather than
    aborting the resume; that call simply runs again.
    """
    keys = set()
    if not runs_path.exists():
        return keys
    with runs_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                keys.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue
    return keys


def planned_jobs(questions: list[dict], systems: tuple[str, ...], repeats: int) -> list[tuple[int, dict, str]]:
    """The (repeat, question, system) calls a run makes, each (system, qid, repeat) once.

    A system or question listed twice (``--systems workflow,workflow``) names
    the same call twice, and the resume key skips the second. Counting it
    would plan a call that never gets its own answer, and the run could never
    be complete, so the plan, its count and the schedule all come from here.
    """
    jobs, keys = [], set()
    for repeat in range(repeats):
        for q in questions:
            for system in systems:
                if (system, q["id"], repeat) not in keys:
                    keys.add((system, q["id"], repeat))
                    jobs.append((repeat, q, system))
    return jobs


def plan_sha256(questions: list[dict], systems: tuple[str, ...], repeats: int) -> str:
    """sha256 of the exact set of (system, qid, repeat) calls a run plans.

    Without duplicates this is the hash runs files already store, so they still resume.
    """
    keys = sorted(f"{s}|{q['id']}|{r}" for r, q, s in planned_jobs(questions, systems, repeats))
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


#: Tries before `run_lock` refuses, 0.1 s apart.
LOCK_ATTEMPTS = 5
#: What a lock held elsewhere raises: EACCES or EDEADLOCK from msvcrt, EAGAIN from flock.
LOCK_BUSY_ERRNOS = {errno.EACCES, errno.EAGAIN, errno.EDEADLK}


@contextmanager
def run_lock(runs_path: Path):
    """Hold an exclusive OS lock on ``<run_id>.lock`` next to the runs file, or raise ValueError.

    Without it, two runners on one run id can both pass `check_resumable` while
    the file is still empty, then each append its own plan: the file then holds
    two plans, which no later resume accepts. `run` holds this lock from that check
    to its last write, so the second runner stops before any call. A
    ``threading.Lock`` would not do: the runners are separate processes. It
    is a lock the OS releases when the process dies, so a crash leaves no
    stale lock behind; the empty ``.lock`` file stays (``runs/*`` is not
    committed), because deleting it could let two runners lock two files.
    A few short retries come first: `check_run_free` holds the lock for an
    instant, and a runner starting at that instant must not be turned away.
    """
    lock_path = Path(runs_path).with_suffix(".lock")
    try:  # a lock file that cannot be made is a refusal too, so the CLI reports it the same way
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = lock_path.open("a+b")
    except OSError as exc:
        raise ValueError(f"cannot lock {lock_path}: the file cannot be opened ({exc}). "
                         f"Make {lock_path.parent} writable and re-run: answers already in it are "
                         "skipped. A different --runs-dir resumes only if its runs files are copied "
                         "there first, after every runner writing them has stopped.") from exc
    with fh:
        for attempt in range(LOCK_ATTEMPTS):
            fh.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                # Only "held by someone else" means another runner; any other
                # error means the file system cannot lock (some network mounts).
                if not isinstance(exc, BlockingIOError) and exc.errno not in LOCK_BUSY_ERRNOS:
                    raise ValueError(f"cannot lock {lock_path} ({exc}). Put the runs folder on a "
                                     "local disk (--runs-dir), with its runs files copied there "
                                     "first, after every runner writing them has stopped, or "
                                     "their answers are paid for again.") from exc
                if attempt == LOCK_ATTEMPTS - 1:
                    raise ValueError(f"{Path(runs_path).name} is being written by another run_compare. "
                                     "Wait for it to finish, or use a new --run-id.") from None
                time.sleep(0.1)
        try:
            yield
        finally:
            fh.seek(0)
            if os.name == "nt":
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def check_run_free(runs_path: Path) -> None:
    """Raise ValueError if another runner holds ``runs_path`` now (see `run_lock`).

    No ``.lock`` file means no runner ever held it, so none is created: a
    launch refused for another reason leaves nothing behind.
    """
    if Path(runs_path).with_suffix(".lock").exists():
        with run_lock(runs_path):
            pass


def check_resumable(runs_path: Path, accepted: str | set[str] | None, plan: str | None = None) -> None:
    """Raise ValueError if ``runs_path`` holds answers to another questions file or plan.

    The resume key is (system, qid, repeat, run_id): it does not see the
    question text. Reusing a run id after editing the questions would keep the
    old answers and score them against the new wording, so a stored
    ``questions_sha256`` outside ``accepted`` (see `questions_hashes`) stops
    the run. A stored ``plan_sha256`` other than ``plan`` stops it too: a
    resume with another ``--limit``, ``--type``, ``--systems`` or ``--repeats``
    would leave one file with two plans, and `eval.report` could no longer
    tell when it is complete. Records written before either hash was stored
    carry none and are not checked.
    """
    accepted = {accepted} if isinstance(accepted, str) else set(accepted or ())
    if not runs_path.exists():
        return
    stored, plans = set(), set()
    with runs_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
                sha, stored_plan = rec.get("questions_sha256"), rec.get("plan_sha256")
            except (json.JSONDecodeError, AttributeError):
                continue
            if sha:
                stored.add(sha)
            if stored_plan:
                plans.add(stored_plan)
    # Questions first: another questions file changes the plan too, and its
    # message is the one that says what to fix.
    other = stored - accepted if accepted else set()
    if other:
        raise ValueError(
            f"{runs_path.name} holds answers to another questions file "
            f"(sha256 {', '.join(sorted(s[:12] for s in other))}, now "
            f"{' or '.join(sorted(s[:12] for s in accepted))}){made_with(other)}. "
            "Use a new --run-id, or the --questions file that run used.")
    if plan and plans - {plan}:
        raise ValueError(
            f"{runs_path.name} was started with other --limit, --type, --systems or --repeats "
            "flags. Use a new --run-id, or the flags that run used.")


def made_with(hashes: set[str]) -> str:
    """", made with eval/<file>" for the eval/ questions file a stored hash names, else ""."""
    names = sorted(f"eval/{p.name}" for p in (PROJECT_ROOT / "eval").glob("questions*.jsonl")
                   if questions_hashes(p) & hashes)
    return f", made with {', '.join(names)}" if names else ""


def _append(path: Path, obj: dict) -> None:
    """Append one JSON line and flush, so a crash loses at most the call in flight."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


PROVIDERS = ("groq", "ollama")


def parse_model_spec(spec: str, default_provider: str) -> tuple[str, str]:
    """Split ``provider:name`` into (provider, name); a bare name keeps the default provider.

    Only a known provider counts as a prefix, because Ollama model names carry
    their own colon (``llama3.2:3b``).
    """
    head, sep, rest = spec.strip().partition(":")
    if sep and head in PROVIDERS and rest:
        return head, rest
    return default_provider, spec.strip()


def model_run_id(run_id: str, provider: str, model: str) -> str:
    """Run id of one model's share of a cross-model batch; also its file name stem.

    Every run of characters outside [A-Za-z0-9_.-] becomes "-", so the file name
    is one plain component that the API's run-name check accepts.
    """
    return f"{run_id}--" + re.sub(r"[^\w.-]+", "-", f"{provider}-{model}").strip("-")


def run_settings(provider: str | None = None, model: str | None = None) -> dict:
    """Provider, model, cache flag, budget and search depth of a run, stored with every record.

    The search depth (``max_search_k``, ``workflow_search_k``) is recorded
    because it moves both the score and the token use: a runs file must say
    which depth produced it.

    ``provider``/``model`` override the configured ones for a cross-model run.
    """
    from rr import settings

    provider = provider or settings.LLM_PROVIDER
    if model is None:
        model = settings.GROQ_MODEL if provider == "groq" else settings.OLLAMA_MODEL
    return {"provider": provider, "model": model, "llm_cache": settings.LLM_CACHE,
            "max_steps": settings.MAX_STEPS, "max_tokens": settings.MAX_TOKENS,
            "max_search_k": settings.MAX_SEARCH_K, "workflow_search_k": settings.WORKFLOW_SEARCH_K}


def _git(repo: Path, *args: str) -> str | None:
    """Output of ``git <args>`` in ``repo``, or None when it is not a git checkout or git is missing."""
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _own_git(repo: Path, *args: str) -> str | None:
    """Like ``_git``, but None unless ``repo`` is itself the root of a git checkout.

    ``git -C`` walks up the folder tree, so a plain folder inside another
    repository (a grounded-rag archive unpacked under route-or-roam by
    RR_FETCH_GROUNDED_RAG, or a ``git archive`` copy) would report the
    enclosing repository's commit as its own.
    """
    top = _git(repo, "rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != Path(repo).resolve():
        return None
    return _git(repo, *args)


def questions_sha256(questions_path: Path) -> str:
    """sha256 of a questions file, the ``questions_sha256`` every record stores.

    CRLF is folded to LF first: a Windows checkout turns the committed LF file
    into CRLF, and the same questions must hash the same on every machine.
    """
    return hashlib.sha256(_lf_bytes(questions_path)).hexdigest()


def _lf_bytes(questions_path: Path) -> bytes:
    """The questions file's bytes with CRLF folded to LF."""
    return Path(questions_path).read_bytes().replace(b"\r\n", b"\n")


def questions_hashes(questions_path: Path) -> set[str]:
    """Every hash a record made from this questions file may store.

    The LF-folded hash, plus the raw-byte hashes older records stored: the
    file as it is here, and the same file in CRLF, as a Windows checkout has
    it, so a run made on Windows still matches on an LF checkout. A file with
    mixed line endings hashed raw on another machine is the one case left out.
    """
    lf = _lf_bytes(questions_path)
    raw = Path(questions_path).read_bytes()
    return {hashlib.sha256(b).hexdigest() for b in (lf, raw, lf.replace(b"\n", b"\r\n"))}


def provenance(questions_path: Path = QUESTIONS_PATH) -> dict:
    """Which code and which questions produced a run, stored with every record.

    ``code_sha`` is route-or-roam's HEAD and ``code_dirty`` says whether files
    other than the outputs (``runs/``, ``reports/``, which a run itself writes)
    differ from it; ``grounded_rag_sha`` is the HEAD of the checkout at
    ``GROUNDED_RAG_PATH`` ("unknown" when that folder is not itself a git
    checkout, as in the Docker image) and ``grounded_rag_dirty`` whether its
    tracked or untracked files differ from that commit (None when unknown);
    ``questions_sha256`` is the hash of the questions file.
    Without it a runs file cannot say what it measured.
    """
    from rr import settings

    root = settings.ROOT
    dirty = _git(root, "status", "--porcelain", "--", ".", ":!runs", ":!reports")
    rag_dirty = _own_git(settings.GROUNDED_RAG_PATH, "status", "--porcelain")
    return {"code_sha": _git(root, "rev-parse", "HEAD") or "unknown",
            "code_dirty": bool(dirty) if dirty is not None else None,
            "grounded_rag_sha": _own_git(settings.GROUNDED_RAG_PATH, "rev-parse", "HEAD") or "unknown",
            "grounded_rag_dirty": bool(rag_dirty) if rag_dirty is not None else None,
            "questions_sha256": questions_sha256(questions_path)}


def estimate(pending: int, max_steps: int, max_tokens: int) -> str:
    """One line: calls still to make and their worst case in LLM calls and tokens."""
    return (f"{pending} call(s) to make; at most {pending * max_steps} LLM calls and "
            f"{pending * max_tokens:,} tokens (budget {max_steps} steps / {max_tokens:,} tokens per call)")


def _default_answer_fn() -> Callable[..., dict]:
    """Import the real ``answer_question`` only when a real run is requested."""
    from rr.run import answer_question

    return answer_question


def make_worker_llms(workers: int, provider: str | None = None, model: str | None = None) -> list:
    """One ChatLLM per worker, each pinned to a single Groq key (capped at the key count).

    Two workers on the same key would both run into that key's rate limit and
    wait on it in turn, which is slower than one worker; with Ollama there is no
    key, so the requested number of workers is kept. ``provider``/``model``
    select another model than the configured one (cross-model runs).
    """
    from rr.llm import ChatLLM

    base = ChatLLM(provider, model)
    if base.provider != "groq":
        return [ChatLLM(provider, model) for _ in range(max(1, workers))]
    n = max(1, min(workers, len(base.keys)))
    llms = []
    for i in range(n):
        llm = ChatLLM(provider, model)
        llm.keys = [base.keys[i]]
        llms.append(llm)
    return llms


def run(
    run_id: str,
    questions: list[dict],
    systems: tuple[str, ...] = SYSTEMS,
    repeats: int = 3,
    runs_dir: Path = RUNS_DIR,
    answer_fn: Callable[..., dict] | None = None,
    sleep_s: float = 0.0,
    log: Callable[[str], None] = print,
    run_meta: dict | None = None,
    llms: list | None = None,
    accepted_hashes: set[str] | None = None,
) -> dict:
    """Execute every missing (system, question, repeat) call and append its record.

    `run_meta` (provider, model, ...) is added to every record. `llms` is the
    list of clients to run with: one entry (or None) runs the calls one after
    the other; several run that many calls at a time, each call borrowing one
    client (see the module docstring). Returns counters {done, skipped, failed}
    so callers and tests can check resume behaviour without re-reading the files.
    Raises ValueError before any call when the runs file was written for another
    questions file or another plan (see `check_resumable`): ``accepted_hashes``
    (the CLI passes `questions_hashes`), else ``run_meta["questions_sha256"]``;
    or when another runner holds the same run id (see `run_lock`).
    """
    runs_path = Path(runs_dir) / f"{run_id}.jsonl"
    accepted = accepted_hashes or (run_meta or {}).get("questions_sha256")
    plan = plan_sha256(questions, systems, repeats)
    # Once before the lock, so a refused run creates no lock file, and again
    # under it, where no other runner can write between the check and the calls.
    check_resumable(runs_path, accepted, plan)
    with run_lock(runs_path):
        check_resumable(runs_path, accepted, plan)
        return _run_locked(run_id, questions, systems, repeats, runs_path, answer_fn, sleep_s, log,
                           run_meta or {}, llms)


def _run_locked(run_id: str, questions: list[dict], systems: tuple[str, ...], repeats: int, runs_path: Path,
                answer_fn: Callable[..., dict] | None, sleep_s: float, log: Callable[[str], None],
                run_meta: dict, llms: list | None) -> dict:
    """The body of `run`, called with the run's lock held and its file checked."""
    from rr.llm import mask_org  # here, not in the except below, so parking a call never fails on an import

    dead_path = runs_path.parent / "dead_letter.jsonl"
    plan = plan_sha256(questions, systems, repeats)
    answer_fn = answer_fn or _default_answer_fn()
    seen = done_keys(runs_path)
    stats = {"done": 0, "skipped": 0, "failed": 0}
    lock = threading.Lock()
    clients: queue.Queue = queue.Queue()
    for llm in (llms or [None]):
        clients.put(llm)
    # Stored with every record: the file alone cannot tell a run read half-way
    # (the questions not reached yet leave no trace) from a finished one.
    # check_resumable keeps one plan per file, so every record carries the same.
    jobs = planned_jobs(questions, systems, repeats)
    planned = len(jobs)

    def one(job: tuple) -> None:
        repeat, q, system = job
        key = record_key(system, q["id"], repeat, run_id)
        with lock:
            if key in seen:
                stats["skipped"] += 1
                return
        # plan_sha256 goes to the dead letter too, so a parked call says which
        # flags it was launched with.
        meta = {"key": key, "run_id": run_id, "system": system, "qid": q["id"],
                "repeat": repeat, "type": q["type"], "plan_sha256": plan}
        llm = clients.get()
        try:
            record = answer_fn(system, q["question"], run_id=run_id, qid=q["id"], llm=llm,
                               injected_passage=q.get("injected_passage"))
            if str(record.get("error") or "").startswith(INFRA_ERROR_PREFIX):
                raise RuntimeError(record["error"])
        except Exception as exc:  # any failure must be parked, not crash the batch
            # Any exception may quote the provider's reply, not only an
            # LLMError (which masks itself), so the organisation id is cut here too.
            with lock:
                stats["failed"] += 1
                _append(dead_path, {**meta, "error": mask_org(f"{type(exc).__name__}: {exc}"),
                                    "traceback": mask_org(traceback.format_exc(limit=5)),
                                    "at": datetime.now(timezone.utc).isoformat()})
            log(mask_org(f"[dead] {system} {q['id']} r{repeat}: {exc}"))
        else:
            with lock:
                _append(runs_path, {**record, **run_meta, **meta, "planned_calls": planned})
                seen.add(key)
                stats["done"] += 1
            log(f"[ok]   {system} {q['id']} r{repeat}")
        finally:
            clients.put(llm)
        if sleep_s:
            time.sleep(sleep_s)

    workers = len(llms) if llms else 1
    if workers == 1:
        for job in jobs:
            one(job)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, jobs))
    return stats


def main(argv: list[str] | None = None) -> None:
    """CLI entry point; see the module docstring for the flags."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-id", required=True, help="Name of the batch; reuse it to resume.")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--systems", default=",".join(SYSTEMS), help="Comma-separated: workflow,agent")
    p.add_argument("--type", dest="qtype", default=None, help="Only this question type.")
    p.add_argument("--limit", type=int, default=None, help="Only the first N questions (after --type).")
    p.add_argument("--sleep", type=float, default=0.0, help="Seconds to wait between calls.")
    p.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--estimate", action="store_true",
                   help="Print the calls still to make and their worst-case cost, then stop.")
    p.add_argument("--workers", type=int, default=1,
                   help="Calls to run at a time, one Groq key each (capped at the key count).")
    p.add_argument("--models", default=None,
                   help="Comma-separated models, one runs file each: name or provider:name "
                        "(default: RR_EVAL_MODELS, else the configured model only).")
    args = p.parse_args(argv)

    # Listed twice is the same system once (see `planned_jobs`), in the order given.
    systems = tuple(dict.fromkeys(s.strip() for s in args.systems.split(",") if s.strip()))
    unknown = set(systems) - set(SYSTEMS)
    if unknown:
        p.error(f"unknown system(s): {', '.join(sorted(unknown))}")
    questions = load_questions(args.questions, args.qtype, args.limit)
    from rr import settings

    raw = args.models if args.models is not None else settings.EVAL_MODELS
    specs = [m for m in raw.split(",") if m.strip()]
    # (run id, provider, model); None/None is the configured model in <run_id>.jsonl.
    targets = [(args.run_id, None, None)] if not specs else [
        (model_run_id(args.run_id, *pm), *pm)
        for pm in (parse_model_spec(m, settings.LLM_PROVIDER) for m in specs)]
    if len({t[0] for t in targets}) < len(targets):
        p.error("--models lists the same model twice")
    accepted = questions_hashes(args.questions)
    plan = plan_sha256(questions, systems, args.repeats)
    # Early refusal, before any model is called. Each `run` checks again under
    # its lock, which is what stops two runners; an estimate only reads, so it
    # may run while another runner writes.
    for run_id, provider, model in targets:
        runs_path = Path(args.runs_dir) / f"{run_id}.jsonl"
        try:
            check_resumable(runs_path, accepted, plan)
            if not args.estimate:
                check_run_free(runs_path)
        except ValueError as exc:
            p.error(str(exc))
    jobs = planned_jobs(questions, systems, args.repeats)
    for run_id, provider, model in targets:
        meta = run_settings(provider, model)
        seen = done_keys(Path(args.runs_dir) / f"{run_id}.jsonl")
        pending = sum(record_key(s, q["id"], r, run_id) not in seen for r, q, s in jobs)
        print(f"run {run_id} with {meta['provider']} {meta['model']} (cache "
              f"{'on' if meta['llm_cache'] else 'off'}): "
              + estimate(pending, meta["max_steps"], meta["max_tokens"]))
    if args.estimate:
        return
    ran: list[str] = []  # models run before a refusal, each with what it left to do
    for run_id, provider, model in targets:
        meta = run_settings(provider, model) | provenance(args.questions)
        llms = make_worker_llms(args.workers, provider, model) if args.workers > 1 else None
        if llms is None and model is not None:
            # A named model needs its own client even with one worker (otherwise
            # answer_question builds the configured model's), holding every key
            # as the default client does.
            from rr.llm import ChatLLM

            llms = [ChatLLM(provider, model)]
        meta["workers"] = len(llms) if llms else 1
        if llms and len(llms) < args.workers:
            print(f"only {len(llms)} worker(s): one Groq key each, and that many keys are configured")
        try:
            stats = run(run_id, questions, systems, args.repeats, args.runs_dir, sleep_s=args.sleep,
                        run_meta=meta, llms=llms, accepted_hashes=accepted)
        except ValueError as exc:
            # Another runner took this model's file since the early check, or
            # its lock file cannot be opened. The lock covers one file, so
            # models run earlier in this launch stay written (and paid for);
            # say which, and which still have parked calls a re-run retries.
            # The refusal may also be a plan that changed under this model's
            # file, so the advice only promises what holds either way.
            done = (f" Already run in this launch: {', '.join(ran)}. Their files are kept, and "
                    "a re-run of the same command, on the same runs folder, skips their answers."
                    if ran else "")
            p.error(f"{exc}{done}")
        ran.append(f"{run_id} ({stats['failed']} calls parked in the dead letter, a re-run retries them)"
                   if stats["failed"] else f"{run_id} (complete)")
        print(f"run {run_id}: {stats}  -> {Path(args.runs_dir) / (run_id + '.jsonl')}")


if __name__ == "__main__":
    main()
