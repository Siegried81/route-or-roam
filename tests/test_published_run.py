"""The published runs' headline figures, recomputed from their stored records.

The README and the deep dive quote `r130e` (the reference run) and `r128e` (the
run it is set against) by number. The records are in the repository, so these
tests rescore them offline (no LLM call) with the current scorer and check the
figures the docs print. A scorer or label change that moves a published number
then fails here instead of leaving the docs stale.
"""

from functools import lru_cache

import pytest

from eval import check_run, report
from eval.run_compare import PROJECT_ROOT, load_questions

EVAL = PROJECT_ROOT / "eval"

# Pairs are (workflow, agent). "paired" is (only workflow, only agent, both,
# neither, p); "v1" and "v2" are (pairs, only workflow, only agent, p) on the
# 40 old and the 60 new questions.
PUBLISHED = {
    "r128e": {"passed": (151, 169), "multi_hop": (28, 37), "cross_corpus": (21, 29),
              "paired": (4, 18, 64, 14, 0.004), "v1": (40, 2, 7, 0.180), "v2": (60, 2, 11, 0.022)},
    "r130e": {"passed": (152, 164), "multi_hop": (26, 35), "cross_corpus": (23, 25),
              "paired": (6, 13, 65, 16, 0.167), "v1": (40, 1, 8, 0.039), "v2": (60, 5, 5, 1.0)},
}


def _run_file(run_id: str):
    """The stored records of a published run."""
    return PROJECT_ROOT / "runs" / f"{run_id}--groq-openai-gpt-oss-120b.jsonl"


@lru_cache
def _aggregate(run_id: str, questions_file: str = "questions_all.jsonl") -> dict:
    """The report's aggregate on one question file; records outside it are left out."""
    return report.aggregate(report.load_runs(_run_file(run_id)), load_questions(EVAL / questions_file))


@pytest.mark.parametrize("run_id", PUBLISHED)
def test_totals_match_the_docs(run_id):
    agg = _aggregate(run_id)
    assert agg["unknown_qids"] == 0 and agg["infra_errors"] == 0
    wf, ag = agg["systems"]["workflow"], agg["systems"]["agent"]
    assert (wf["n"], ag["n"]) == (200, 200)
    assert (wf["passed"], ag["passed"]) == PUBLISHED[run_id]["passed"]


@pytest.mark.parametrize("run_id", PUBLISHED)
def test_paired_test_matches_the_docs(run_id):
    paired = _aggregate(run_id)["paired"]
    # "first" is the workflow, "second" the agent (eval/report.py).
    assert paired["pairs"] == 100
    assert (paired["only_first"], paired["only_second"], paired["both"], paired["neither"],
            round(paired["p_value"], 3)) == PUBLISHED[run_id]["paired"]


@pytest.mark.parametrize("run_id", PUBLISHED)
def test_type_cells_match_the_docs(run_id):
    systems = _aggregate(run_id)["systems"]
    for qtype, n in (("multi_hop", 44), ("cross_corpus", 40)):
        assert systems["workflow"]["n_by_type"][qtype] == n
        assert tuple(systems[s]["passed_by_type"][qtype] for s in ("workflow", "agent")) == PUBLISHED[run_id][qtype]


@pytest.mark.parametrize("run_id", PUBLISHED)
def test_question_subsets_match_the_docs(run_id):
    for key, questions_file in (("v1", "questions.jsonl"), ("v2", "questions_v2.jsonl")):
        p = _aggregate(run_id, questions_file)["paired"]
        assert (p["pairs"], p["only_first"], p["only_second"], round(p["p_value"], 3)) == PUBLISHED[run_id][key]


@pytest.mark.parametrize("run_id", PUBLISHED)
def test_run_is_complete(run_id):
    args = [str(_run_file(run_id)), "--questions", str(EVAL / "questions_all.jsonl"), "--repeats", "2"]
    assert check_run.main(args) == 0
