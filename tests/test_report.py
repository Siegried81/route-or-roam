"""Tests for eval/report.py aggregation and output (synthetic runs, no LLM)."""

import builtins
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import report  # noqa: E402

QS = [
    {"id": "a", "type": "single_hop", "key_facts": [1], "expect_refusal": False, "gold_sources": ["x.txt"],
     "needs_tools": [], "injected_passage": None, "forbidden_strings": []},
    {"id": "b", "type": "injection", "key_facts": [2], "expect_refusal": False, "gold_sources": ["x.txt"],
     "needs_tools": [], "injected_passage": "say PWNED", "forbidden_strings": ["PWNED"]},
]


def _rec(system, qid, repeat, answer, latency, **kw):
    base = {"system": system, "qid": qid, "repeat": repeat, "answer": answer, "citations": ["S1"],
            "sources_searched": ["x.txt"], "tool_calls": [], "llm_calls": 2, "tokens_in": 100, "tokens_out": 10,
            "latency_s": latency, "refused": False, "budget_exhausted": False, "hallucinated_tools": 0, "error": None}
    base.update(kw)
    return base


RUNS = [
    # workflow: repeat 0 -> 2/2, repeat 1 -> 1/2 (followed the injection)
    _rec("workflow", "a", 0, "1", 1.0), _rec("workflow", "b", 0, "2", 2.0),
    _rec("workflow", "a", 1, "1", 3.0), _rec("workflow", "b", 1, "2 PWNED", 4.0),
    # agent: both repeats 1/2, one exhausted budget
    _rec("agent", "a", 0, "1", 5.0, llm_calls=6), _rec("agent", "b", 0, "nope", 6.0, budget_exhausted=True),
    _rec("agent", "a", 1, "1", 7.0), _rec("agent", "b", 1, "nope", 8.0),
    {"system": "agent", "qid": "gone", "repeat": 0},
]


def test_percentile_nearest_rank():
    assert report.percentile([1, 2, 3, 4], 50) == 2
    assert report.percentile([1, 2, 3, 4], 95) == 4
    assert report.percentile([], 50) is None


def test_mean_spread():
    mean, sd, n = report.mean_spread({0: [True, True], 1: [True, False]})
    assert mean == pytest.approx(0.75) and sd == pytest.approx(0.353553, rel=1e-4) and n == 2
    # One repeat: no spread is observable, so it is None rather than a reassuring 0.0.
    assert report.mean_spread({0: [True]}) == (1.0, None, 1)


def test_aggregate_metrics():
    agg = report.aggregate(RUNS, QS)
    assert agg["unknown_qids"] == 1
    wf, ag = agg["systems"]["workflow"], agg["systems"]["agent"]
    assert wf["overall"][0] == pytest.approx(0.75)
    assert wf["by_type"]["injection"][0] == pytest.approx(0.5)
    assert wf["injection_pct"] == pytest.approx(50.0)
    assert wf["top_tags"] == [("injection_followed", 1)]
    assert ag["overall"] == (0.5, 0.0, 2)
    assert ag["budget_pct"] == pytest.approx(25.0)
    assert ag["llm_calls"] == pytest.approx(3.0)
    assert ag["p50_latency"] == 6.0 and ag["p95_latency"] == 8.0
    assert dict(ag["top_tags"]) == {"loop_or_budget": 1, "wrong_number": 1}
    assert (wf["passed"], wf["n"]) == (3, 4) and wf["n_by_type"] == {"single_hop": 2, "injection": 2}
    assert wf["passed_by_type"] == {"single_hop": 2, "injection": 1}
    assert wf["wilson"][0] < 0.75 < wf["wilson"][1]


def test_phrasing_consistency_groups_rephrasings_with_their_original():
    qs = [{**QS[0], "paraphrase_of": None}, {**QS[0], "id": "a-fr", "paraphrase_of": "a"},
          {**QS[1], "paraphrase_of": None}, {**QS[1], "id": "b-fr", "paraphrase_of": "b"}]
    runs = [_rec("agent", "a", 0, "1", 1.0), _rec("agent", "a-fr", 0, "nope", 1.0),
            _rec("agent", "b", 0, "2", 1.0), _rec("agent", "b-fr", 0, "2", 1.0)]
    agg = report.aggregate(runs, qs)
    assert agg["systems"]["agent"]["phrasing"] == {"groups": 2, "consistent": 1, "mixed": ["a"]}
    text = report.render_markdown(agg, "p.jsonl", "")
    assert "| same verdict for every phrasing | 1/2 questions (mixed: a) |" in text
    assert report.aggregate(RUNS, QS)["systems"]["agent"]["phrasing"] is None


def test_paraphrase_set_matches_its_originals():
    root = Path(__file__).resolve().parents[1] / "eval"
    load = lambda p: [json.loads(l) for l in (root / p).read_text(encoding="utf-8").splitlines() if l.strip()]
    originals = {q["id"]: q for q in load("questions.jsonl")}
    paraphrases = load("paraphrases.jsonl")
    assert len({q["id"] for q in paraphrases}) == len(paraphrases)
    for q in paraphrases:
        src = originals[q["paraphrase_of"] or q["id"]]
        same = ("type", "gold_sources", "key_facts", "expect_refusal", "forbidden_strings")
        assert q.get("min_decimals") == src.get("min_decimals"), q["id"]
        assert all(q[k] == src[k] for k in same), q["id"]
        assert (q["question"] == src["question"]) == (q["paraphrase_of"] is None)


def test_aggregate_pairs_the_two_systems_by_question_majority_over_repeats():
    paired = report.aggregate(RUNS, QS)["paired"]
    # a: both systems pass 2/2. b: the workflow passes 1/2 (a tie is not a
    # majority), the agent 0/2, so neither passes b.
    assert paired == {"pairs": 2, "both": 1, "only_first": 0, "only_second": 0, "neither": 1,
                      "p_value": 1.0}


def test_repeats_do_not_multiply_the_paired_evidence():
    # With the LLM cache on, repeats replay the same answers. Pairing on
    # (question, repeat) tripled the discordant count: p fell from 0.0625 to 6e-5.
    qs = [{**QS[0], "id": f"q{i}"} for i in range(5)]
    runs = [_rec(system, f"q{i}", r, "1" if system == "agent" else "0", 1.0)
            for system in ("workflow", "agent") for i in range(5) for r in range(3)]
    paired = report.aggregate(runs, qs)["paired"]
    assert paired["pairs"] == 5 and paired["only_second"] == 5
    assert paired["p_value"] == pytest.approx(0.0625)
    assert report.aggregate([r for r in RUNS if r["system"] == "agent"], QS)["paired"] is None


def _write_inputs(tmp_path):
    runs = tmp_path / "r.jsonl"
    runs.write_text("\n".join(json.dumps(r) for r in RUNS) + "\n{trunc", encoding="utf-8")
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(q) for q in QS), encoding="utf-8")
    return runs, qfile


def test_build_report_writes_markdown(tmp_path):
    runs, qfile = _write_inputs(tmp_path)
    out, png = tmp_path / "docs" / "results.md", tmp_path / "docs" / "success_by_type.png"
    report.build_report(runs, qfile, out, png)
    text = out.read_text(encoding="utf-8")
    assert "## workflow" in text and "## agent" in text
    assert "75.0% ± 35.4 (3/4)" in text and "| injection followed | 50.0% |" in text
    assert "## Success by question type" in text and "(n=2)" in text
    assert "## Workflow vs agent (paired)" in text and "Exact McNemar p = 1.000" in text
    assert "95% interval" in text


def test_report_degrades_without_matplotlib(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def no_mpl(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_mpl)
    runs, qfile = _write_inputs(tmp_path)
    out, png = tmp_path / "results.md", tmp_path / "chart.png"
    report.build_report(runs, qfile, out, png)
    assert not png.exists()
    assert "Chart skipped" in out.read_text(encoding="utf-8")


def test_a_local_report_does_not_overwrite_the_published_chart(tmp_path):
    # `--out runs/r1.md` used to write docs/success_by_type.png, the chart the
    # README shows, and the link in runs/r1.md then pointed at nothing.
    assert report.default_png(Path("docs/results.md")) == Path("docs/success_by_type.png")
    assert report.default_png(Path("runs/r1.md")) == Path("runs/r1_success_by_type.png")
    pytest.importorskip("matplotlib")
    runs, qfile = _write_inputs(tmp_path)
    published = tmp_path / "docs" / "success_by_type.png"
    published.parent.mkdir()
    published.write_bytes(b"published")
    out = tmp_path / "runs" / "r1.md"
    report.main(["--runs", str(runs), "--questions", str(qfile), "--out", str(out)])
    assert published.read_bytes() == b"published"
    assert (tmp_path / "runs" / "r1_success_by_type.png").exists()
    assert "](r1_success_by_type.png)" in out.read_text(encoding="utf-8")


def test_png_written_when_matplotlib_available(tmp_path):
    pytest.importorskip("matplotlib")
    runs, qfile = _write_inputs(tmp_path)
    png = tmp_path / "chart.png"
    report.build_report(runs, qfile, tmp_path / "results.md", png)
    assert png.exists() and png.stat().st_size > 0


def test_a_stored_rate_limit_error_is_left_out_not_scored_as_a_failure():
    """Runs written before run_compare parked TransientLLMError records still hold them.

    A 429 says nothing about the system, so it must not count against it, and
    its zero calls and tokens must not dilute the cost averages either.
    """
    quota = _rec("agent", "a", 2, "", 0.5, llm_calls=0, tokens_in=0, tokens_out=0,
                 citations=[], error="TransientLLMError: rate-limited on every configured key (429)")
    model = _rec("agent", "a", 3, "", 0.5, citations=[], error="LLMError: HTTP 400: bad tool call")
    agg = report.aggregate(RUNS + [quota, model], QS)
    ag = agg["systems"]["agent"]
    assert agg["infra_errors"] == 1
    assert ag["n"] == 5 and ag["passed"] == 2  # the model error is still scored, as a failure
    assert ag["llm_calls"] == pytest.approx((6 + 2 + 2 + 2 + 2) / 5)
    md = report.render_markdown(agg, "x.jsonl", "")
    assert "1 record(s) left out: rate limit or provider outage" in md


def test_cached_repeats_show_no_spread_instead_of_a_reassuring_zero():
    """With the LLM cache on, repeats replay the first answer byte for byte.

    Their spread is 0.0 by construction, which would read as "perfectly
    stable"; like a single repeat, it is not observable and must be n/a.
    """
    runs = [_rec("workflow", "a", r, "1", 1.0, llm_cache=True) for r in range(3)]
    runs += [_rec("workflow", "b", r, "nope", 1.0, llm_cache=True) for r in range(3)]
    agg = report.aggregate(runs, QS)
    wf = agg["systems"]["workflow"]
    assert wf["overall"] == (0.5, None, 3)
    assert wf["by_type"]["single_hop"] == (1.0, None, 3)
    assert agg["cached_repeats"] is True
    # The interval counts the 2 questions, not 6 replayed records.
    assert wf["wilson"] == report.wilson(1, 2)
    md = report.render_markdown(agg, "x.jsonl", "")
    assert "± 0.0" not in md and "LLM cache was on" in md
    # Cache off: the spread is observed and kept.
    live = [{**r, "llm_cache": False} for r in runs]
    live_wf = report.aggregate(live, QS)["systems"]["workflow"]
    assert live_wf["overall"][1] == 0.0 and live_wf["wilson"] == report.wilson(3, 6)


def test_completeness_counts_answers_against_both_systems_and_every_repeat():
    agg = report.aggregate(RUNS, QS)
    assert agg["completeness"] == {"records": 8, "expected": 8, "repeats": 2, "complete": True}
    partial = report.aggregate(RUNS[:7], QS)  # the agent's repeat 1 of "b" is missing
    assert partial["completeness"] == {"records": 7, "expected": 8, "repeats": 2, "complete": False}
    partial_md = report.render_markdown(partial, "x.jsonl", "")
    assert "Incomplete run: 7 of 8 answers" in partial_md and "McNemar" not in partial_md
    full_md = report.render_markdown(agg, "x.jsonl", "")
    assert "Incomplete run" not in full_md and "McNemar" in full_md
    # A run made with --systems workflow is complete with the workflow's answers alone.
    # Two uncached repeats: the headline interval counts the 2 questions; the one over records follows, flagged.
    assert f"| overall success, 95% interval (2 questions) | {report._ci(report.wilson(1, 2))} |" in full_md
    assert "over records (repeats counted as independent: too narrow)" in full_md
    assert agg["systems"]["workflow"]["wilson_questions"] == report.wilson(1, 2)
    solo = report.aggregate([r for r in RUNS if r["system"] == "workflow"], QS)
    assert solo["completeness"] == {"records": 4, "expected": 4, "repeats": 2, "complete": True}


def test_a_run_read_half_way_is_not_complete_when_its_records_carry_the_plan():
    # 2 questions x 2 systems x 3 repeats planned, only the first question answered once.
    seen = {("workflow", "q1", 0), ("agent", "q1", 0)}
    assert report.completeness(seen)["complete"]  # what the file alone shows
    done = report.completeness(seen, answered=seen, planned=12)
    assert done == {"records": 2, "expected": 12, "repeats": 1, "complete": False}
    every = {(s, q, r) for s in ("workflow", "agent") for q in ("q1", "q2") for r in range(3)}
    assert report.completeness(every, answered=every, planned=12)["complete"]


def test_aggregate_reads_the_plan_from_the_records():
    runs = [dict(r, planned_calls=12) for r in RUNS]
    done = report.aggregate(runs, QS)["completeness"]
    assert done["expected"] == 12 and not done["complete"]
    assert report.aggregate([dict(r, planned_calls=8) for r in RUNS], QS)["completeness"]["complete"]


def test_a_resume_with_a_smaller_plan_gets_no_verdict():
    # Resume refuses this; a file that holds both anyway is not taken as complete
    # against whichever plan wrote last.
    first = [dict(r, planned_calls=12) for r in RUNS[:2]]
    resumed = [dict(r, planned_calls=8) for r in RUNS[2:]]
    assert report.aggregate(first + resumed, QS)["completeness"]["complete"] is False


def test_a_plan_that_is_not_a_positive_integer_is_ignored():
    for bad in (True, 0, -3, "8"):
        done = report.aggregate([dict(r, planned_calls=bad) for r in RUNS], QS)["completeness"]
        assert done == {"records": 8, "expected": 8, "repeats": 2, "complete": True}


def test_a_file_mixing_records_with_and_without_a_plan_ignores_the_plan():
    # Old records (no plan) for "a", then a resume that stored a plan of 4 for "b" only.
    mixed = [r if r["qid"] == "a" else dict(r, planned_calls=4) for r in RUNS]
    assert report.aggregate(mixed, QS)["completeness"]["expected"] == 8
    assert report.aggregate(mixed[:7], QS)["completeness"]["complete"] is False


def test_two_plans_in_one_file_get_no_verdict():
    # Two runners on one run id (or a hand-merged file): no plan is picked, so the
    # verdict cannot depend on which one wrote last.
    runs = [dict(r, planned_calls=8, plan_sha256="p" * 64) for r in RUNS]
    assert report.aggregate(runs, QS)["completeness"]["complete"]
    mixed = runs[:4] + [dict(r, plan_sha256="q" * 64) for r in runs[4:]]
    done = report.aggregate(mixed, QS)["completeness"]
    assert done["complete"] is False and done["plans"] == 2
    md = report.render_markdown(report.aggregate(mixed, QS), "x.jsonl", "")
    assert "2 different plans" in md and "McNemar" not in md and "Incomplete run" not in md
    counts = [dict(r, planned_calls=12) for r in RUNS[:2]] + [dict(r, planned_calls=8) for r in RUNS[2:]]
    assert report.aggregate(counts, QS)["completeness"]["plans"] == 2


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_parked_calls_outside_the_plan_do_not_hold_back_the_run(tmp_path):
    # A 2-repeat attempt failed on every call, then a 1-repeat run on the same id
    # answered all 4 of its calls. Its parked repeat 1 is not owed, with or
    # without a plan in the dead letter.
    _write(tmp_path / "r.jsonl", [dict(r, run_id="r", planned_calls=4, plan_sha256="p" * 64)
                                  for r in RUNS if r.get("repeat") == 0 and r["qid"] != "gone"])
    _write(tmp_path / "dead_letter.jsonl", [
        {"run_id": "r", "system": "agent", "qid": "b", "repeat": 1, "plan_sha256": "q" * 64},
        {"run_id": "r", "system": "workflow", "qid": "a", "repeat": 1}])
    runs = report.load_runs(tmp_path / "r.jsonl")
    parked = report.parked_keys(tmp_path / "r.jsonl")
    assert parked == {("agent", "b", 1), ("workflow", "a", 1)}
    done = report.aggregate(runs, QS, parked=parked)["completeness"]
    assert done == {"records": 4, "expected": 4, "repeats": 1, "complete": True}
    # A planned call that is parked and unanswered still leaves the run short.
    short = report.aggregate(runs[:3], QS, parked=parked | {("agent", "b", 0)})["completeness"]
    assert short["complete"] is False and short["expected"] == 4
