"""Pieces both graphs share, so the comparison differs only in control flow.

Same answer rules (grounded-rag's SYSTEM_PROMPT plus the fence and an exact
refusal sentence), same budgeted LLM step with backoff, same tool recording,
same verification and same result shape. If one system needed a special case
here, the comparison would no longer be like for like.
"""

from __future__ import annotations

import math
from typing import TypedDict

from rr import budget as budget_mod
from rr import fence, grounded, settings
from rr.llm import LLMError, call_with_backoff, mask_org
from rr.refusal import detect_refusal
from rr.tools import ToolResult, safe_calculate

BUDGET_MESSAGE = "I stopped before finishing: the run hit its step or token budget, so I won't guess."
LOOP_MESSAGE = "I stopped before finishing: the run kept repeating the same tool call, so I won't guess."

CORPUS_LINES = "\n".join(f"- {name}: {desc}" for name, desc in settings.CORPUS_DESCRIPTIONS.items())

# Both corpora are English. Questions often come in French, and gpt-oss then
# searched in French, which missed the article it needed (sh08, sh09, mh08 on
# 14 October): BM25 and the embedder rank the English wording far higher.
QUERY_LANGUAGE_RULE = ("Both corpora are in English: write every search query in English, "
                       "even when the question is asked in French.")

# grounded-rag's own answer prompt, extended only with what both systems need:
# the fence rule, the sid naming and an exact refusal sentence we can detect.
ANSWER_SYSTEM = (
    f"{grounded.SYSTEM_PROMPT}\n\n"
    "Each source has an id such as S1 in its tag; cite it as [S1].\n"
    f"{fence.FENCE_INSTRUCTION}\n"
    f"If the sources do not contain the answer, reply exactly: {grounded.REFUSAL_MESSAGE}"
)


class RunState(TypedDict, total=False):
    """Graph state for either system; every value is plain data so it can be checkpointed."""

    question: str
    injected_passage: str | None
    budget: dict
    passages: list[dict]          # run-wide registry, index i holds sid S{i+1}
    tool_calls: list[dict]        # trace: {name, args, ok, error}
    hallucinated_tools: int
    answer: str
    refused: bool
    cited_refusal: bool           # refused although the answer carried valid citations
    citations: list[str]
    verify: dict
    retry_used: bool
    stop_reason: str | None       # max_steps | max_tokens | loop | error
    error: str | None
    # workflow only
    plan: dict
    calc_output: str | None
    answer_attempts: int
    # agent only
    messages: list[dict]
    pending: list[dict]           # tool calls awaiting guard/approval/execution
    call_keys: list[str]
    loop_hits: int


def initial_state(question: str, injected_passage: str | None = None) -> RunState:
    """A fresh run state with an unused budget."""
    return RunState(question=question, injected_passage=injected_passage,
                    budget=budget_mod.new_budget(), passages=[], tool_calls=[],
                    hallucinated_tools=0, answer="", refused=False, citations=[], verify={},
                    retry_used=False, answer_attempts=0, stop_reason=None, error=None)


def llm_step(llm, state: RunState, messages: list[dict], **kwargs):
    """Make one budgeted LLM call; return (response or None, state updates).

    Checks the budget first and stops gracefully instead of calling when it is
    used up. Transient failures are retried with backoff; a permanent failure is
    recorded in `error` rather than raised, so a run always produces a result.
    """
    reason = budget_mod.exhausted(state["budget"])
    if reason:
        return None, {"stop_reason": reason}
    try:
        resp = call_with_backoff(lambda: llm.chat(messages, **kwargs))
    except LLMError as exc:
        return None, {"stop_reason": "error", "error": f"{type(exc).__name__}: {exc}"}
    return resp, {"budget": budget_mod.charge(state["budget"], resp.tokens_in, resp.tokens_out)}


def record_tool(state: RunState, name: str, args: dict, result: ToolResult) -> dict:
    """State updates for one executed (or rejected) tool call."""
    return {
        "tool_calls": state["tool_calls"] + [{"name": name, "args": args, "ok": result.ok,
                                              "error": result.error}],
        "passages": state["passages"] + (result.new_passages or []),
        "hallucinated_tools": state["hallucinated_tools"] + (result.error == "hallucinated_tool"),
    }


def as_retrieved(passages: list[dict]) -> list:
    """Rebuild grounded-rag Retrieved objects (in sid order) for its verifier."""
    return [grounded.Retrieved(grounded.Chunk(id=p["chunk_id"], text=p["text"], source=p["source"],
                                              ordinal=i, corpus=""), p["score"])
            for i, p in enumerate(passages)]


def is_refusal(answer: str) -> bool:
    """True when the answer declines to answer, with or without citations.

    The exact refusal sentence of grounded-rag (any of its languages, repeated
    or padded) is one case; the rule in rr/refusal.py covers the rest: every
    sentence a refusal, or a strong refusal followed only by a description of
    what the sources contain, even with [S#] markers. A hesitation followed by a
    claim ("I'm not sure, but revenue was 416 billion [S1].") is an answer, and
    so is a claim before the refusal sentence: scoring either as a refusal would
    pass an unanswerable question on a made-up figure.
    """
    return detect_refusal(answer)


#: Scales a calculator result may be written at: as computed, as a percentage,
#: or expanded from thousands, millions, billions or trillions (25,126 computed
#: on figures in millions, written "$25.1 billion", is 25126 x 1e6).
_RESULT_SCALES = (1, 100, 1e3, 1e6, 1e9, 1e12)


def calculator_values(tool_calls: list[dict] | None) -> list[float]:
    """The results of the calculations that ran, recomputed from their recorded expressions.

    The trace keeps each call's expression, not its output; the calculator is a
    pure function, so recomputing gives the exact value the model was shown. A
    rejected call (`ok` false) contributes nothing.
    """
    values = []
    for call in tool_calls or []:
        if call.get("name") != "calculate" or not call.get("ok"):
            continue
        try:
            values.append(abs(float(safe_calculate(call["args"]["expression"]))))
        except (KeyError, TypeError, ValueError, ArithmeticError):
            continue
    return values


def _significant_digits(figure: str) -> int:
    """How many significant digits a normalised figure is written with ("6.4" 2, "104700000000" 4)."""
    digits = figure.replace(".", "").lstrip("0") if "." in figure else figure.strip("0")
    return max(len(digits), 1)


def is_calculator_result(figure: str, values: list[float]) -> bool:
    """True when `figure` is one of `values`, at some scale, rounded as the figure is written.

    "6.4" matches 6.42551 and "25100000000" matches 25126 (millions), because a
    model rounds what it reports; 6.5 or 25.2 billion do not. A figure written
    with a single significant digit ("100") would match a wide range by rounding,
    so it counts only when equal to a result.
    """
    target = float(figure)
    digits = _significant_digits(figure)
    for value in values:
        for scale in _RESULT_SCALES:
            scaled = value * scale
            if math.isclose(scaled, target, rel_tol=1e-9, abs_tol=1e-9):
                return True
            if digits >= 2 and scaled and math.isclose(float(f"{scaled:.{digits}g}"), target,
                                                       rel_tol=1e-9):
                return True
    return False


def check_answer(answer: str, passages: list[dict], *, question: str = "",
                 tool_calls: list[dict] | None = None) -> dict:
    """Apply grounded-rag's cite-or-refuse rule and verifier to a draft answer.

    With no passages at all the answer becomes the refusal message, whatever the
    model wrote: an answer with no evidence is ungrounded by definition. Returns
    the updates for answer, refused, citations and verify.

    grounded-rag's figure check fails any number a cited sentence states that
    its source does not carry. Both systems here also compute, so two kinds of
    figure are accepted on top of it: a result of a calculation that ran
    (`tool_calls`), since a correct total or growth rate is in no source by
    definition, and a number the question itself gives ("Article 50", "fiscal
    2025"), which restates the user's premise rather than asserting a new fact.
    Any other figure absent from the cited source still fails, arithmetic done
    without the calculator included.
    """
    if not passages:
        answer = grounded.REFUSAL_MESSAGE
    # gpt-oss often cites as 【S1】; grounded-rag's normaliser rewrites it to [S1]
    # so the stored answer, the UI and the score all see the same citations.
    answer = grounded.gr_answer.normalize_citations(answer)
    report = grounded.verify(answer, as_retrieved(passages))
    refused = is_refusal(answer)
    cited_refusal = refused and bool(report.valid_citations)
    given = grounded.figures_in(question)
    values = calculator_values(tool_calls)
    unsupported = [n for n in report.unsupported_numbers
                   if n not in given and not is_calculator_result(n, values)]
    ok = report.ok or (not report.invalid_citations and not unsupported
                       and report.grounding_score >= grounded.VERIFY_MIN_GROUNDING)
    return {
        "answer": answer,
        "refused": refused,
        "cited_refusal": cited_refusal,
        "citations": [] if refused else [f"S{i}" for i in report.valid_citations],
        "verify": {"ok": ok, "grounding": round(report.grounding_score, 3),
                   "invalid_citations": report.invalid_citations,
                   "uncited_sentences": report.uncited_sentences,
                   "unsupported_numbers": unsupported},
    }


def verify_feedback(verify: dict) -> str:
    """The message sent back for the single retry after a failed verification.

    It names what failed, figures included: with only "unsupported claims" the
    model could not tell what to fix and often took the refusal it was offered.
    """
    problems = []
    if verify.get("invalid_citations"):
        problems.append(f"citations {verify['invalid_citations']} do not match any source id")
    if verify.get("grounding", 1) < grounded.VERIFY_MIN_GROUNDING:
        problems.append("too much of the answer is not supported by the cited sources")
    if verify.get("unsupported_numbers"):
        problems.append(f"the figures {', '.join(verify['unsupported_numbers'])} appear neither in "
                        "the sources cited for them nor in a calculator result")
    return ("Your answer failed verification: " + ("; ".join(problems) or "unsupported claims")
            + ". Rewrite it using only the sources, citing each claim with its id, "
              f"or reply exactly: {grounded.REFUSAL_MESSAGE}")


#: Prefix of a record's error when a run got no answer and no search could read a corpus.
SEARCH_ERROR_PREFIX = "SearchUnavailable"
SEARCH_DOWN_MESSAGE = ("The document search is unavailable right now, so this question was not "
                       "answered. Please try again in a minute.")


def stop_updates(stop_reason: str | None) -> dict:
    """Final answer fields when a run stops on its budget or a loop instead of answering."""
    message = LOOP_MESSAGE if stop_reason == "loop" else BUDGET_MESSAGE
    return {"answer": message, "refused": False, "cited_refusal": False, "citations": []}


def _search_outage(state: RunState) -> dict:
    """Error fields for a run that ended without an answer because a search broke, else nothing.

    Judged per corpus: one where a search raised and none succeeded was never
    read, so "not in the documents" would be false, and an unanswerable question
    would score as passed during an outage. A search that worked on a later try
    clears its corpus. A loop or budget stop counts like a refusal: a model that
    keeps asking again for a broken search is not the one at fault.
    """
    unanswered = state.get("refused") or state.get("answer") in (LOOP_MESSAGE, BUDGET_MESSAGE)
    if not unanswered or state.get("error"):
        return {}
    searches = [c for c in state.get("tool_calls") or [] if c.get("name") == "search_documents"]
    read = {c["args"].get("corpus") for c in searches if c.get("ok")}
    for call in searches:
        error = str(call.get("error") or "")
        if error.startswith("tool_error") and call["args"].get("corpus") not in read:
            return {"error": f"{SEARCH_ERROR_PREFIX}: {error}", "answer": SEARCH_DOWN_MESSAGE,
                    "refused": False, "cited_refusal": False}
    return {}


def to_result(state: RunState, *, run_id: str, system: str, qid: str, latency_s: float) -> dict:
    """Project a final state onto the answer_question result contract."""
    state = {**state, **_search_outage(state)}
    b = state.get("budget") or budget_mod.new_budget()
    passages = state.get("passages") or []
    return {
        "run_id": run_id,
        "system": system,
        "qid": qid,
        "answer": state.get("answer", ""),
        "citations": list(state.get("citations") or []),
        "sources_searched": list(dict.fromkeys(p["source"] for p in passages)),
        "tool_calls": [{**c, "error": mask_org(c["error"])} if isinstance(c.get("error"), str) else c
                       for c in state.get("tool_calls") or []],
        "llm_calls": b["steps"],
        "tokens_in": b["tokens_in"],
        "tokens_out": b["tokens_out"],
        "latency_s": round(latency_s, 3),
        "refused": bool(state.get("refused")),
        "cited_refusal": bool(state.get("cited_refusal")),
        "budget_exhausted": state.get("stop_reason") in ("max_steps", "max_tokens"),
        "stop_reason": state.get("stop_reason"),
        "injection_flags": fence.count_flags(passages),
        "hallucinated_tools": int(state.get("hallucinated_tools") or 0),
        # Masked here because every record passes through: `rr.run` turns any
        # exception into this text, not only an LLMError (which masks itself).
        "error": mask_org(state["error"]) if isinstance(state.get("error"), str) else state.get("error"),
    }
