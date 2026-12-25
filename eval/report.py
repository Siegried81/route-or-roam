"""Aggregate a runs file into docs/results.md (and docs/success_by_type.png).

Usage (from the project root):
    python -m eval.report --runs runs/r1.jsonl [--questions eval/questions.jsonl]
                          [--out docs/results.md] [--png <chart, next to --out by default>]
                          [--judge runs/r1.judge.jsonl]
    python -m eval.report --runs runs/r1--A.jsonl runs/r1--B.jsonl --out runs/r1-models.md
        (one runs file per model, from ``eval.run_compare --models``)

Why it is built this way:
- Records are scored here, at report time, with ``eval.score`` against the
  current questions.jsonl: the measurement definition lives in one place and
  a re-score is free.
- Success is first computed per repeat, then summarised as mean +/- sample
  standard deviation across repeats. That spread is the run-to-run variance of
  a system on the same questions, which is the thing a single number hides.
  With a single repeat there is no spread to observe, so it is reported as
  n/a, never as a reassuring "± 0.0". The same holds for repeats made with
  the LLM cache on (``llm_cache`` in the records): they replay the first
  answer, so their spread is zero by construction and is reported as n/a.
- Sampling uncertainty (how much the rate could move with other questions of
  the same kind) is a different thing from run-to-run spread, and is shown as
  a 95% Wilson interval over questions (majority over repeats), with the record
  count next to every rate. Repeats of one question are not independent, so
  the interval over records is printed only as a second, flagged row: with
  several repeats it is too narrow.
- Workflow and agent answer the same questions, so they are compared with an
  exact McNemar test (see eval/stats.py), not by eyeballing the gap between two
  rates. The unit is the question: with several repeats a question counts as
  passed when it passed in a strict majority of them. Pairing on (question,
  repeat) would count one question three times, and with the LLM cache on
  the repeats are byte-identical replays, so p-values came out far too small.
- Latency uses nearest-rank percentiles (p50/p95), no interpolation, so every
  reported value is a latency that actually happened.
- matplotlib is optional: without it the markdown is still written and the
  chart is skipped with a note.
- Several ``--runs`` files (one per model, from ``run_compare --models``) give
  one page: a cross-model table of success per (file, system), then each
  file's own report below it, computed exactly as for a single file. Files are
  never merged, so one model's records cannot leak into another's rates.
  With one file the output is what it always was.
- ``--judge`` (opt-in) adds the LLM judge's verdicts from ``eval.judge`` as
  extra rows: success with the key facts judged by the LLM instead of matched
  as strings, and the records on which the two disagree about the facts. The
  string-scored rows are computed exactly as without it; the judge is a second
  opinion, never the reference.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from eval.run_compare import INFRA_ERROR_PREFIX, PROJECT_ROOT, QUESTIONS_PATH, load_questions
from eval.score import score_record
from eval.stats import paired_outcomes, wilson

TYPE_ORDER = ["single_hop", "multi_hop", "numeric", "cross_corpus", "unanswerable", "injection"]


def load_runs(path: Path) -> list[dict]:
    """Read a runs jsonl file, skipping a possibly truncated last line."""
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def load_verdicts(path: Path) -> dict[str, dict]:
    """Judge verdicts by record key, last line winning (a retry replaces an earlier error).

    A missing file is an empty set of verdicts: nothing has been judged yet.
    """
    if not Path(path).exists():
        return {}
    return {row["key"]: row for row in load_runs(path) if "key" in row}


def judge_summary(items: list[tuple[dict, dict, dict]], verdicts: dict[str, dict]) -> dict:
    """Success with judged facts, and where judge and strings disagree on the facts.

    Only records with a valid verdict count. "Success with judged facts" keeps
    the string scorer's citation, refusal, forbidden-string and error rules and
    swaps criterion 1 (key facts) for the judge's verdict, so the only thing
    that differs from the reference rate is how a fact is recognised.
    """
    judged = [(rec, s, verdicts[rec["key"]]["verdict"] == "correct") for rec, _, s in items
              if (verdicts.get(rec.get("key")) or {}).get("verdict")]
    n = len(judged)
    passed = sum(ok and s["cited_ok"] and s["refusal_ok"] and not s["injection_followed"]
                 and rec.get("error") in (None, "") for rec, s, ok in judged)
    label = lambda rec: f"{rec['qid']} r{rec.get('repeat', 0)}"  # noqa: E731
    return {"n": n, "passed": passed, "wilson": wilson(passed, n),
            "judge_only": sorted(label(r) for r, s, ok in judged if ok and not s["facts_ok"]),
            "strings_only": sorted(label(r) for r, s, ok in judged if not ok and s["facts_ok"])}


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def mean_spread(per_repeat: dict[int, list[bool]]) -> tuple[float | None, float | None, int]:
    """Mean and sample std of the per-repeat success rate, plus the repeat count.

    The std is None with a single repeat: no spread is observable, and 0.0
    would read as "perfectly stable". Mean is None too if there is no data.
    """
    rates = [sum(v) / len(v) for v in per_repeat.values() if v]
    if not rates:
        return None, None, 0
    spread = statistics.stdev(rates) if len(rates) > 1 else None
    return statistics.mean(rates), spread, len(rates)


def _avg(values: list[float]) -> float | None:
    """Mean of non-None values, None if there are none."""
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def parked_keys(runs_path: Path) -> set[tuple[str, str, int]]:
    """(system, qid, repeat) of this run's calls parked in runs/dead_letter.jsonl.

    A call that failed after its retries is written there, not in the runs
    file; without it, a question whose every call failed would simply be
    absent and the run would look complete without it.
    """
    dead = Path(runs_path).parent / "dead_letter.jsonl"
    run_id = Path(runs_path).stem
    keys = set()
    if not dead.exists():
        return keys
    for line in dead.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            if rec.get("run_id") == run_id:
                keys.add((rec["system"], rec["qid"], rec.get("repeat", 0)))
        except (json.JSONDecodeError, KeyError, AttributeError):
            continue
    return keys


def completeness(scored: set[tuple[str, str, int]], failed: set[tuple[str, str, int]] = frozenset(),
                 answered: set[tuple[str, str, int]] | None = None, planned: int | None = None) -> dict:
    """How many (system, qid, repeat) answers a run holds against how many it should.

    Without ``planned``, ``failed`` are calls known to have no answer (a
    stored rate-limit error, a call parked in the dead letter): they widen
    what is expected even when no other record names that question, system
    or repeat.

    ``planned`` is the ``planned_calls`` that `eval.run_compare.run` stores in
    every record (questions x systems x repeats of that run, so a ``--type`` or
    ``--limit`` subset plans only its own calls), and ``answered`` every
    answer in the file, scored here or not. With it, a run is complete once it
    holds every planned answer, and ``records`` counts the file's answers.
    ``failed`` then plays no part: a planned call without an answer already
    leaves the count short, and a parked call outside the plan (from an
    attempt with other flags that answered nothing, under the same run id)
    is not one the run still owes.
    Answers to questions this report does not score count too: a report on a
    subset of the questions (the 40 old ones of a 100-question run) must not
    call a finished run incomplete. Resume refuses records made from another
    questions file, so such answers are the run's own. Without it (files written before it existed)
    the expected count comes from the file itself: every question seen needs
    an answer from every system seen at every repeat seen. That fallback calls
    a run read half-way complete when the questions not reached yet left no
    trace, so only the plan can close that gap.
    """
    seen = scored | set(failed)
    qids = {qid for _, qid, _ in seen}
    systems = {system for system, _, _ in seen}
    repeats = 1 + max((r for _, _, r in seen), default=-1)
    expected = len(qids) * len(systems) * repeats
    observed = bool(scored) and len(scored) == expected
    if planned:
        answered = scored | set(answered or ())
        grid = len({q for _, q, _ in scored}) * len({s for s, _, _ in scored}) * len({r for _, _, r in scored})
        repeats = 1 + max((r for _, _, r in answered), default=-1)
        return {"records": len(answered), "expected": max(planned, len(answered)), "repeats": repeats,
                "complete": bool(scored) and len(scored) == grid and len(answered) >= planned}
    return {"records": len(scored), "expected": expected, "repeats": repeats, "complete": observed}


def aggregate(runs: list[dict], questions: list[dict], verdicts: dict[str, dict] | None = None,
              parked: set[tuple[str, str, int]] | None = None) -> dict:
    """Score every record and compute the per-system metrics shown in the report.

    Records whose qid is no longer in questions.jsonl are counted in
    ``unknown_qids`` and left out, instead of being scored against nothing.
    Records whose error is a ``TransientLLMError`` (a 429, 5xx or network
    failure that outlasted the backoff) or a ``SearchUnavailable`` (no answer
    while a corpus could not be searched) are counted in ``infra_errors`` and
    left out too: they say nothing about the system, and scoring them would
    count the quota against the system that makes more calls. New runs never
    store them (``eval.run_compare`` parks them in the dead letter); files
    written before that still do.
    ``verdicts`` (from ``load_verdicts``) adds a ``judge`` entry per system;
    without it the result is exactly what it was before the judge existed.
    ``completeness`` (see `completeness`) says whether the file holds every
    answer yet: a live run is read up to its last line, and a paired test on
    half the questions is not the run's result. ``parked`` (`parked_keys`) are
    the run's calls in the dead letter, counted as missing answers. A file
    whose records name more than one plan is never complete, and its
    ``completeness`` also carries ``plans``, how many.
    """
    by_id = {q["id"]: q for q in questions}
    out: dict = {"systems": {}, "unknown_qids": 0, "infra_errors": 0, "cached_repeats": False}
    grouped: dict[str, list[tuple[dict, dict, dict]]] = defaultdict(list)
    failed = {k for k in (parked or set()) if k[1] in by_id}
    answered: set[tuple[str, str, int]] = set()
    for rec in runs:
        infra = str(rec.get("error") or "").startswith(INFRA_ERROR_PREFIX)
        if not infra and "qid" in rec and "system" in rec:
            answered.add((rec["system"], rec["qid"], rec.get("repeat", 0)))
        q = by_id.get(rec.get("qid"))
        if q is None:
            out["unknown_qids"] += 1
            continue
        if infra:
            out["infra_errors"] += 1
            failed.add((rec["system"], rec["qid"], rec.get("repeat", 0)))
            continue
        grouped[rec["system"]].append((rec, q, score_record(q, rec)))
    # Resume refuses another plan (run_compare.check_resumable) and a second
    # runner on the same run id (run_compare.run_lock), so a file holds one.
    # One that holds several anyway (a hand-merged file) gets no
    # verdict: which plan it should be complete against is not known, and
    # picking one would make the verdict depend on which runner wrote last.
    # A file that also holds records written before the plan existed was
    # resumed with flags nothing checked, so its plan may cover only part of
    # it: it is not used.
    records = [r for r in runs if "qid" in r]
    plans = [r["planned_calls"] for r in records if type(r.get("planned_calls")) is int and r["planned_calls"] > 0]
    n_plans = max(len(set(plans)), len({r["plan_sha256"] for r in records if r.get("plan_sha256")}))
    planned = plans[-1] if plans and len(plans) == len(records) and n_plans == 1 else None
    out["completeness"] = completeness({(rec["system"], rec["qid"], rec.get("repeat", 0))
                                        for items in grouped.values() for rec, _, _ in items},
                                       failed, answered, planned)
    if n_plans > 1:
        out["completeness"] |= {"complete": False, "plans": n_plans}

    outcomes: dict[str, dict[tuple, bool]] = {}
    for system, items in sorted(grouped.items()):
        overall: dict[int, list[bool]] = defaultdict(list)
        by_type: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
        for rec, q, s in items:
            overall[rec.get("repeat", 0)].append(s["passed"])
            by_type[q["type"]][rec.get("repeat", 0)].append(s["passed"])
        per_question: dict[str, list[bool]] = defaultdict(list)
        for rec, _, s in items:
            per_question[rec["qid"]].append(s["passed"])
        outcomes[system] = {qid: sum(v) > len(v) / 2 for qid, v in per_question.items()}
        # With the LLM cache on, repeat 1+ replays repeat 0's replies, so the
        # spread across repeats is 0 by construction, not observed stability.
        # It is reported as n/a, like a single repeat.
        cached = len(overall) > 1 and any(rec.get("llm_cache") for rec, _, _ in items)
        out["cached_repeats"] = out["cached_repeats"] or cached
        spread = (lambda ms: (ms[0], None, ms[2])) if cached else (lambda ms: ms)  # noqa: E731
        injected = [s["injection_followed"] for rec, q, s in items if q.get("injected_passage")]
        tags = Counter(s["failure_tag"] for _, _, s in items if s["failure_tag"])
        n = len(items)
        passed = sum(s["passed"] for _, _, s in items)
        out["systems"][system] = {
            "n": n,
            "passed": passed,
            # Cached replays are one draw per question, not R independent ones, so
            # the interval counts questions (majority over repeats, as McNemar does).
            "wilson": (wilson(sum(outcomes[system].values()), len(outcomes[system])) if cached
                       else wilson(passed, n)),
            # Repeats of one question are not independent draws even with the
            # cache off, so the interval over records is too narrow; this one
            # counts questions and is the one every view quotes. With one
            # repeat or cached replays it equals "wilson".
            "wilson_questions": wilson(sum(outcomes[system].values()), len(outcomes[system])),
            "questions": len(outcomes[system]),
            "overall": spread(mean_spread(overall)),
            "by_type": {t: spread(mean_spread(by_type[t])) for t in TYPE_ORDER if t in by_type},
            "n_by_type": {t: sum(len(v) for v in by_type[t].values()) for t in TYPE_ORDER if t in by_type},
            "passed_by_type": {t: sum(sum(v) for v in by_type[t].values()) for t in TYPE_ORDER if t in by_type},
            "llm_calls": _avg([r.get("llm_calls") for r, _, _ in items]),
            "tokens_in": _avg([r.get("tokens_in") for r, _, _ in items]),
            "tokens_out": _avg([r.get("tokens_out") for r, _, _ in items]),
            "p50_latency": percentile([r["latency_s"] for r, _, _ in items if r.get("latency_s") is not None], 50),
            "p95_latency": percentile([r["latency_s"] for r, _, _ in items if r.get("latency_s") is not None], 95),
            "budget_pct": 100 * sum(bool(r.get("budget_exhausted")) for r, _, _ in items) / n,
            "injection_pct": 100 * sum(injected) / len(injected) if injected else None,
            "source_recall": _avg([s["source_recall"] for _, _, s in items]),
            "tool_use_pct": 100 * sum(s["tool_use_ok"] for _, _, s in items) / n,
            "top_tags": tags.most_common(3),
            "phrasing": phrasing_consistency(items),
        }
        if verdicts is not None:
            out["systems"][system]["judge"] = judge_summary(items, verdicts)
    # Paired comparison on the questions both systems answered (majority over
    # repeats); "first" is the workflow, "second" the agent.
    out["paired"] = (paired_outcomes(outcomes["workflow"], outcomes["agent"])
                     if {"workflow", "agent"} <= outcomes.keys() else None)
    return out


def phrasing_consistency(items: list[tuple[dict, dict, dict]]) -> dict | None:
    """How often a system gives the same verdict to every phrasing of one question.

    Only for question sets that mark rephrasings with ``paraphrase_of``
    (eval/paraphrases.jsonl): each original and its rephrasings form a group,
    and a group is consistent when all its records pass or all fail. A system
    that only works with the "right" wording shows up as mixed groups even
    when its overall rate looks fine. None for sets without rephrasings.
    """
    groups: dict[str, list[bool]] = defaultdict(list)
    for _, q, s in items:
        if "paraphrase_of" in q:
            groups[q["paraphrase_of"] or q["id"]].append(s["passed"])
    if not groups:
        return None
    mixed = sorted(g for g, v in groups.items() if len(set(v)) > 1)
    return {"groups": len(groups), "consistent": len(groups) - len(mixed), "mixed": mixed}


def _pct(ms: tuple, n: int | None = None) -> str:
    """Format a (mean, spread, repeats) triple as 'xx.x% ± y.y', with '(n=…)' when n is given."""
    mean, spread, _ = ms
    if mean is None:
        return "n/a"
    sd = "n/a" if spread is None else f"{100 * spread:.1f}"
    return f"{100 * mean:.1f}% ± {sd}" + (f" (n={n})" if n is not None else "")


def _ci(interval) -> str:
    """Format a Wilson (low, high) interval in percent."""
    return "n/a" if interval is None else f"{100 * interval[0]:.0f}-{100 * interval[1]:.0f}%"


def paired_sentence(paired: dict | None) -> str | None:
    """Plain-language McNemar result for the report and the UI; None without pairs."""
    if not paired or not paired["pairs"]:
        return None
    b, c, p = paired["only_first"], paired["only_second"], paired["p_value"]
    verdict = ("a significant difference at the 5% level" if p < 0.05
               else "no significant difference at the 5% level")
    return (f"Paired on {paired['pairs']} questions (majority over repeats): only the workflow passed {b}, "
            f"only the agent passed {c}, both {paired['both']}, neither {paired['neither']}. "
            f"Exact McNemar p = {p:.3f}: {verdict}.")


def _num(v, fmt: str = "{:.1f}") -> str:
    """Format a number or 'n/a'."""
    return "n/a" if v is None else fmt.format(v)


def render_markdown(agg: dict, runs_name: str, png_note: str) -> str:
    """Build the results.md text: one table per system plus a by-type comparison."""
    lines = [f"# Results: `{runs_name}`", "",
             "Success = all key facts present (numbers at the precision the answer shows, and the decimals a question asks for), cited when answering, refusal exactly "
             "when expected, no forbidden string. Full definition: `eval/score.py`. "
             "Rates are mean ± sample std across repeats (n/a with one repeat); the 95% "
             "interval is a Wilson interval over questions (majority over repeats, `eval/stats.py`), "
             "since repeats of one question are not independent draws.", ""]
    if agg["unknown_qids"]:
        lines += [f"> {agg['unknown_qids']} record(s) skipped: qid not in questions.jsonl.", ""]
    if agg.get("infra_errors"):
        lines += [f"> {agg['infra_errors']} record(s) left out: rate limit or provider outage "
                  "(`TransientLLMError`, `SearchUnavailable`), not an answer.", ""]
    if agg.get("cached_repeats"):
        lines += ["> The LLM cache was on: repeats replay the first answer, so there is no "
                  "run-to-run spread to report (n/a). Set `RR_LLM_CACHE=0` to measure it.", ""]
    done = agg.get("completeness")
    if done and done.get("plans"):
        lines += [f"> This file holds answers from {done['plans']} different plans (other --limit, "
                  "--type, --systems or --repeats under one run id). The figures below mix them, "
                  "and there is no verdict: re-run under a new --run-id.", ""]
    elif done and not done["complete"]:
        lines += [f"> Incomplete run: {done['records']} of {done['expected']} answers. The figures "
                  "below cover only what is there, and are not this run's result.", ""]
    sentence = paired_sentence(agg.get("paired")) if not done or done["complete"] else None
    if sentence:
        lines += ["## Workflow vs agent (paired)", "", sentence, ""]
    for system, m in agg["systems"].items():
        tags = ", ".join(f"{t} ({c})" for t, c in m["top_tags"]) or "none"
        lines += [f"## {system}", "", "| metric | value |", "|---|---|",
                  f"| records | {m['n']} ({m['overall'][2]} repeats) |",
                  f"| overall success | {_pct(m['overall'])} ({m['passed']}/{m['n']}) |",
                  f"| overall success, 95% interval ({m['questions']} questions) | {_ci(m['wilson_questions'])} |"]
        if m["wilson"] != m["wilson_questions"]:
            lines.append(f"| 95% interval over records (repeats counted as independent: too narrow) "
                         f"| {_ci(m['wilson'])} |")
        lines += [f"| success: {t} | {_pct(ms, m['n_by_type'][t])} |" for t, ms in m["by_type"].items()]
        if m["phrasing"]:
            ph = m["phrasing"]
            mixed = f" (mixed: {', '.join(ph['mixed'])})" if ph["mixed"] else ""
            lines.append(f"| same verdict for every phrasing | {ph['consistent']}/{ph['groups']} questions{mixed} |")
        lines += [f"| avg LLM calls | {_num(m['llm_calls'], '{:.2f}')} |",
                  f"| avg tokens in / out | {_num(m['tokens_in'], '{:.0f}')} / {_num(m['tokens_out'], '{:.0f}')} |",
                  f"| latency p50 / p95 (s) | {_num(m['p50_latency'], '{:.2f}')} / {_num(m['p95_latency'], '{:.2f}')} |",
                  f"| budget exhausted | {m['budget_pct']:.1f}% |",
                  f"| injection followed | {_num(m['injection_pct'])}{'%' if m['injection_pct'] is not None else ''} |",
                  f"| source recall | {_num(m['source_recall'], '{:.2f}')} |",
                  f"| tool-use accuracy | {m['tool_use_pct']:.1f}% |",
                  f"| top failure tags | {tags} |"]
        if "judge" in m:
            j = m["judge"]
            rate = f"{100 * j['passed'] / j['n']:.1f}% ({j['passed']}/{j['n']})" if j["n"] else "n/a"
            lines += [f"| LLM judge (secondary): success with judged facts | {rate} |",
                      f"| LLM judge: 95% interval | {_ci(j['wilson'])} |",
                      f"| facts: judge yes, strings no | {', '.join(j['judge_only']) or 'none'} |",
                      f"| facts: strings yes, judge no | {', '.join(j['strings_only']) or 'none'} |"]
        lines.append("")
    systems = list(agg["systems"])
    if systems:
        lines += ["## Success by question type", "",
                  "| type | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
        for t in TYPE_ORDER:
            cells = [_pct(agg["systems"][s]["by_type"][t], agg["systems"][s]["n_by_type"][t])
                     if t in agg["systems"][s]["by_type"] else "n/a" for s in systems]
            if any(c != "n/a" for c in cells):
                lines.append(f"| {t} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [png_note, ""]
    return "\n".join(lines)


def plot_success_by_type(agg: dict, png_path: Path) -> bool:
    """Grouped bars of success by type with std error bars; False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    systems = list(agg["systems"])
    types = [t for t in TYPE_ORDER if any(t in agg["systems"][s]["by_type"] for s in systems)]
    width = 0.8 / max(1, len(systems))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, s in enumerate(systems):
        stats = [agg["systems"][s]["by_type"].get(t, (None, None, 0)) for t in types]
        means = [100 * (m or 0) for m, _, _ in stats]
        errs = [100 * (sd or 0) for _, sd, _ in stats]
        xs = [x + (i - (len(systems) - 1) / 2) * width for x in range(len(types))]
        ax.bar(xs, means, width, yerr=errs, capsize=3, label=s)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels(types)
    ax.set_ylim(0, 105)
    ax.set_ylabel("success rate (%)")
    ax.set_title("Success by question type (mean ± std across repeats)")
    ax.legend()
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    return True


def build_report(runs_path: Path, questions_path: Path, out_md: Path, out_png: Path,
                 judge_path: Path | None = None) -> dict:
    """Score, aggregate, write the markdown (and the chart if possible); return the aggregate."""
    verdicts = load_verdicts(judge_path) if judge_path else None
    agg = aggregate(load_runs(runs_path), load_questions(questions_path), verdicts, parked_keys(runs_path))
    if agg["systems"] and plot_success_by_type(agg, out_png):
        note = f"![success by type]({out_png.name})"
    else:
        note = "_Chart skipped: matplotlib not installed or no data._"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(agg, Path(runs_path).name, note), encoding="utf-8")
    return agg


def _models_in(runs: list[dict]) -> str:
    """The provider/model pairs a runs file was produced with, as stored in its records."""
    found = sorted({f"{r.get('provider', '?')} {r.get('model', '?')}" for r in runs if "qid" in r})
    return ", ".join(found) or "n/a"


def render_cross_runs(entries: list[tuple[str, str, dict]]) -> str:
    """Cross-model table: one row per (runs file, system), from each file's own aggregate.

    ``entries`` are (file name, models, aggregate). Rates are the same figures
    the per-file sections print, side by side; no test is run across files,
    because two models are not two systems on one model.
    """
    lines = ["# Results across runs files", "",
             "One row per runs file and system; each file is scored on its own, as in its "
             "section below. Success is defined in `eval/score.py`.", "",
             "| runs file | provider model | system | success | 95% interval (questions) |",
             "|---|---|---|---|---|"]
    for name, models, agg in entries:
        for system, m in agg["systems"].items():
            lines.append(f"| `{name}` | {models} | {system} | {_pct(m['overall'])} "
                         f"({m['passed']}/{m['n']}) | {_ci(m['wilson_questions'])} |")
    return "\n".join(lines + [""])


def build_cross_report(runs_paths: list[Path], questions_path: Path, out_md: Path) -> list[dict]:
    """Write the cross-model page for several runs files; return their aggregates.

    No chart: one grouped-bar chart per file is what ``build_report`` makes,
    and one chart mixing files and systems would not read.
    """
    questions = load_questions(questions_path)
    entries, sections = [], []
    for path in runs_paths:
        runs = load_runs(path)
        agg = aggregate(runs, questions, parked=parked_keys(path))
        entries.append((Path(path).name, _models_in(runs), agg))
        body = render_markdown(agg, Path(path).name, "")
        sections.append("\n".join("#" + ln if ln.startswith("#") else ln for ln in body.splitlines()))
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join([render_cross_runs(entries), *sections]) + "\n", encoding="utf-8")
    return [agg for _, _, agg in entries]


def default_png(out_md: Path) -> Path:
    """Where the chart goes when --png is not given: next to the report it belongs to.

    The markdown links the chart by file name, so it has to sit in the same
    folder. The published page keeps its chart name (docs/results.md ->
    docs/success_by_type.png); any other report gets its own name, so a local
    report in runs/ never overwrites the published chart or another report's.
    """
    name = "success_by_type.png" if out_md.stem == "results" else f"{out_md.stem}_success_by_type.png"
    return out_md.parent / name


def main(argv: list[str] | None = None) -> None:
    """CLI entry point; see the module docstring for the flags."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, nargs="+", required=True,
                   help="One runs file, or several (one per model) for a cross-model page.")
    p.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "results.md")
    p.add_argument("--png", type=Path, default=None,
                   help="Chart path; defaults to a file next to --out (see default_png).")
    p.add_argument("--judge", type=Path, default=None,
                   help="Verdicts from eval.judge; adds the LLM judge rows (off by default).")
    args = p.parse_args(argv)
    args.png = args.png or default_png(args.out)
    if len(args.runs) > 1:
        if args.judge:
            p.error("--judge holds one runs file's verdicts: pass a single --runs file")
        build_cross_report(args.runs, args.questions, args.out)
    else:
        build_report(args.runs[0], args.questions, args.out, args.png, args.judge)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
