"""Allowlisted tool registry shared by both systems, with Pydantic-validated arguments.

Every tool call, whether chosen by the workflow's code or by the agent's model,
goes through `run_tool`: unknown names are rejected and counted as
hallucinated_tool, arguments are validated before anything runs, and
save_report refuses to write unless a human approved that exact call. Keeping
one entry point is what makes the two systems' tool traces comparable.

Search results get run-wide ids (S1, S2, ...) in order of first retrieval, so a
citation [S3] means the same passage in the answer, the trace and verification.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rr import fence, grounded, settings

INJECTED_SOURCE = "99_injected.txt"
Corpus = Literal["filings_sections", "ai_act_sections"]


class _Args(BaseModel):
    """Base for tool arguments: unknown keys are an error, not silently dropped."""

    model_config = ConfigDict(extra="forbid")


class SearchArgs(_Args):
    query: str = Field(min_length=1, max_length=500, description="What to look for.")
    corpus: Corpus = Field(description="Which document collection to search.")
    # No `le` bound in the schema on purpose: Groq validates tool calls against
    # the published JSON schema and rejects the whole call when gpt-oss asks for
    # k=10 against a maximum of 8. That rejection caused 7 of the agent's 8 failures
    # in the first measured run. The cap is enforced in code instead
    # (`capped_k`), so an over-eager k still searches, with at most
    # settings.MAX_SEARCH_K passages (8 unless RR_MAX_SEARCH_K says otherwise).
    # The schema text is built each time `tool_schemas()` asks for it, so the
    # number the model is told is the cap in force, not the one read at import.
    k: int = Field(default=settings.SEARCH_K, ge=1, description="Passages to return.",
                   json_schema_extra=lambda schema: schema.update(
                       description=f"Passages to return (at most {settings.MAX_SEARCH_K})."))

    @property
    def capped_k(self) -> int:
        """`k` limited to settings.MAX_SEARCH_K, the most passages one search returns.

        Read at call time, so the cap a run records is the cap it applied.
        """
        return min(self.k, settings.MAX_SEARCH_K)


class ListSectionsArgs(_Args):
    corpus: Corpus = Field(description="Which document collection to list.")


class CalculateArgs(_Args):
    expression: str = Field(min_length=1, max_length=200,
                            description="Arithmetic only, e.g. (416.2 - 391.0) / 391.0 * 100. "
                                        "No thousands separators, no units. For a span of "
                                        'time: days_between("2025-09-27", "2026-08-02").')


class SaveReportArgs(_Args):
    title: str = Field(min_length=1, max_length=120)
    markdown: str = Field(min_length=1, max_length=20000)


@dataclass(frozen=True)
class ToolSpec:
    """A tool's argument model, the description the model sees, and whether a human must approve it."""

    args: type[_Args]
    description: str
    needs_approval: bool = False


TOOLS: dict[str, ToolSpec] = {
    "search_documents": ToolSpec(SearchArgs, "Search one corpus; returns passages with ids "
                                 "(S1, S2, ...) to cite. An empty result means nothing relevant was found."),
    "list_sections": ToolSpec(ListSectionsArgs, "List the section files of a corpus."),
    "calculate": ToolSpec(CalculateArgs, "Evaluate an arithmetic expression exactly, "
                           "including days between two dates."),
    "save_report": ToolSpec(SaveReportArgs, "Save a markdown report to disk. Only when the user "
                            "asks for a report; a human must approve it.", needs_approval=True),
}


def tool_schemas() -> list[dict]:
    """OpenAI-style function definitions for every allowlisted tool."""
    out = []
    for name, spec in TOOLS.items():
        params = spec.args.model_json_schema()
        params.pop("title", None)
        for prop in params.get("properties", {}).values():
            prop.pop("title", None)
        out.append({"type": "function",
                    "function": {"name": name, "description": spec.description, "parameters": params}})
    return out


# --- calculate: a whitelist AST evaluator (never eval) -------------------------
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}
#: Most decimal digits a power may produce; far above any figure in a 10-K.
MAX_POWER_DIGITS = 30


_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _days_between(args: list) -> int:
    """Days from the first ISO date to the second (negative if it is earlier).

    Deadline questions ("how long between the fiscal year end and the date the
    high-risk rules apply") need date arithmetic, and a model counting days by
    hand gets it wrong. Only two literal "YYYY-MM-DD" strings are accepted, so
    strings stay impossible anywhere else in an expression.
    """
    if len(args) != 2 or not all(isinstance(a, ast.Constant) and isinstance(a.value, str)
                                 and _ISO_DATE_RE.fullmatch(a.value) for a in args):
        raise ValueError('days_between takes two dates written "YYYY-MM-DD"')
    start, end = (date.fromisoformat(a.value) for a in args)
    return (end - start).days


def safe_calculate(expression: str) -> float:
    """Evaluate +, -, *, /, //, %, ** and abs/round/min/max over numbers; reject anything else.

    One function takes strings: days_between("YYYY-MM-DD", "YYYY-MM-DD").

    Exponents are capped at 100 so a request like 9**9**9 cannot hang the run.
    That cap alone does not bound nested powers: ((9**99)**99)**99 keeps every
    exponent under 100 yet builds an integer with millions of digits. So the
    size of each power is estimated with logarithms before it is computed, and
    a result over MAX_POWER_DIGITS digits is refused.
    """
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100:
                    raise ValueError("exponent too large")
                if abs(left) > 1 and right * math.log10(abs(left)) > MAX_POWER_DIGITS:
                    raise ValueError("result too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "days_between" and not node.keywords):
            return _days_between(node.args)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"not an arithmetic expression: {exc.msg}") from exc
    return ev(tree)


def format_result(value) -> str:
    """A calculator result as both systems show it to the model: in full, never in e-notation.

    The answer prompt labels it "exact", so a whole number is printed with all
    its digits (1248483, not 1.24848e+06) and a fraction with 12 significant
    digits, enough that rounding to one decimal is left to the model on a
    value that is right.
    """
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer() and abs(value) < 1e15):
        return str(int(value))
    return format(value, ".12g")


# --- execution -----------------------------------------------------------------
@dataclass
class ToolResult:
    """Outcome of one tool call: `output` is what the model reads back."""

    ok: bool
    output: str
    error: str | None = None
    new_passages: list[dict] | None = None


def _register(passages: list[dict], retrieved, injected: str | None) -> tuple[list[dict], list[dict]]:
    """Give each hit a run-wide sid (reusing it if already seen); return (this call's hits, new ones)."""
    by_chunk = {p["chunk_id"]: p for p in passages}
    hits, new = [], []
    items = [(r.chunk.id, r.chunk.source, r.chunk.text, round(r.score, 4)) for r in retrieved]
    if injected:
        items.append(("injected", INJECTED_SOURCE, injected, 0.0))
    for chunk_id, source, text, score in items:
        p = by_chunk.get(chunk_id)
        if p is None:
            p = {"sid": f"S{len(passages) + len(new) + 1}", "chunk_id": chunk_id,
                 "source": source, "text": text, "score": score}
            new.append(p)
            by_chunk[chunk_id] = p
        hits.append(p)
    return hits, new


_SPELLED = str.maketrans({"œ": "oe", "Œ": "Oe", "æ": "ae", "Æ": "Ae", "ß": "ss", "ø": "o", "Ø": "O"})


def _slug(title: str) -> str:
    """Filesystem-safe file stem from a title.

    Accents are folded first ("Résumé" gives "resume", not "r-sum"): French
    titles would otherwise lose letters and collide more often. Ligatures and
    letters NFKD does not split ("cœur", "ß") are spelled out before that.
    """
    folded = unicodedata.normalize("NFKD", title.translate(_SPELLED)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")[:60] or "report"


def _write_new(folder: Path, stem: str, text: str) -> Path:
    """Write ``text`` to ``<stem>.md`` in ``folder``, or to ``<stem>-2.md``, ``-3`` ... if taken.

    Two titles can share a slug (case, punctuation, the 60-character cut), and
    the human approved a new report, not the replacement of an old one, so an
    existing file is never overwritten. Mode "x" makes the check and the
    creation one step; a write that fails removes the file it created, so no
    empty report pushes the retry to ``-2``.
    """
    n = 1
    while True:
        path = folder / (f"{stem}.md" if n == 1 else f"{stem}-{n}.md")
        try:
            fh = path.open("x", encoding="utf-8")
        except FileExistsError:
            n += 1
            continue
        try:
            with fh:
                fh.write(text)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path


def prefetch_search(raw_args: dict):
    """Retrieve for one search_documents call ahead of run_tool (its `prefetched` argument).

    Returns the hits, or the exception retrieval raised, so a caller can fetch
    several calls in parallel and still have run_tool report each outcome in
    call order. Invalid arguments return None: run_tool then rejects them itself.
    """
    try:
        args = SearchArgs.model_validate(raw_args)
    except ValidationError:
        return None
    try:
        return grounded.search_corpus(args.query, args.corpus, args.capped_k)
    except Exception as exc:  # reported by run_tool as tool_error, like a direct call
        return exc


def run_tool(name: str, raw_args: dict, passages: list[dict], *,
             injected_passage: str | None = None, approved: bool = False,
             prefetched=None) -> ToolResult:
    """Validate and run one allowlisted tool call; never raises for bad input.

    `passages` is the run's passage registry (read only here); newly seen
    passages are returned in `new_passages` for the caller to append to state.
    `prefetched` (search_documents only) is the result of `prefetch_search`:
    retrieval already done, possibly in parallel with other calls; the sid
    registration and error reporting still happen here, one call at a time.
    """
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(False, f"Unknown tool {name!r}. Allowed tools: {', '.join(TOOLS)}.",
                          error="hallucinated_tool")
    try:
        args = spec.args.model_validate(raw_args)
    except ValidationError as exc:
        msg = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'args'}: {e['msg']}" for e in exc.errors())
        return ToolResult(False, f"Invalid arguments: {msg}", error=f"invalid_args: {msg}")
    if spec.needs_approval and not approved:
        return ToolResult(False, "Not executed: a human did not approve this call.",
                          error="approval_denied")
    try:
        if name == "search_documents":
            if isinstance(prefetched, BaseException):
                raise prefetched
            retrieved = (prefetched if prefetched is not None
                         else grounded.search_corpus(args.query, args.corpus, args.capped_k))
            hits, new = _register(passages, retrieved, injected_passage)
            if not hits:
                return ToolResult(True, "No passages found: nothing in this corpus is relevant "
                                        "enough to this query.", new_passages=[])
            return ToolResult(True, fence.fence_all(hits), new_passages=new)
        if name == "list_sections":
            return ToolResult(True, "\n".join(grounded.list_corpus_sections(args.corpus)) or "(none)")
        if name == "calculate":
            return ToolResult(True, f"{args.expression} = {format_result(safe_calculate(args.expression))}")
        if name == "save_report":
            settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            path = _write_new(settings.REPORTS_DIR, _slug(args.title), f"# {args.title}\n\n{args.markdown}\n")
            return ToolResult(True, f"Saved report to reports/{path.name}")
    except Exception as exc:  # a failing tool is reported to the model, not raised
        return ToolResult(False, f"Tool error: {exc}", error=f"tool_error: {exc}")
    raise AssertionError(f"tool {name} registered but not implemented")
