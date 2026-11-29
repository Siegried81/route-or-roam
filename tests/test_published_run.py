"""The published run's headline figures, recomputed from its stored records.

The README and the deep dive quote `r128e` by number. The records are in the
repository, so this test rescores them offline (no LLM call) with the current
scorer and checks the figures the docs print. A scorer or label change that
moves a published number then fails here instead of leaving the docs stale.
"""

from eval import check_run, report
from eval.run_compare import PROJECT_ROOT, load_questions

EVAL = PROJECT_ROOT / "eval"
RUN_FILE = PROJECT_ROOT / "runs" / "r128e--groq-openai-gpt-oss-120b.jsonl"
RUNS = report.load_runs(RUN_FILE)
AGG = report.aggregate(RUNS, load_questions(EVAL / "questions_all.jsonl"))


def _paired(questions_file: str) -> dict:
    """Paired counts on one question subset; records outside it are left out."""
    return report.aggregate(RUNS, load_questions(EVAL / questions_file))["paired"]


def test_r128e_totals_match_the_docs():
    assert AGG["unknown_qids"] == 0 and AGG["infra_errors"] == 0
    wf, ag = AGG["systems"]["workflow"], AGG["systems"]["agent"]
    assert (wf["n"], wf["passed"]) == (200, 151)
    assert (ag["n"], ag["passed"]) == (200, 169)


def test_r128e_paired_test_matches_the_docs():
    paired = AGG["paired"]
    # "first" is the workflow, "second" the agent (eval/report.py).
    assert paired["pairs"] == 100
    assert (paired["only_first"], paired["only_second"], paired["both"], paired["neither"]) == (4, 18, 64, 14)
    assert round(paired["p_value"], 3) == 0.004


def test_r128e_type_cells_match_the_docs():
    wf, ag = AGG["systems"]["workflow"], AGG["systems"]["agent"]
    assert (wf["n_by_type"]["multi_hop"], wf["n_by_type"]["cross_corpus"]) == (44, 40)
    assert (wf["passed_by_type"]["multi_hop"], ag["passed_by_type"]["multi_hop"]) == (28, 37)
    assert (wf["passed_by_type"]["cross_corpus"], ag["passed_by_type"]["cross_corpus"]) == (21, 29)


def test_r128e_question_subsets_match_the_docs():
    v1 = _paired("questions.jsonl")
    assert (v1["pairs"], v1["only_first"], v1["only_second"]) == (40, 2, 7)
    assert round(v1["p_value"], 2) == 0.18
    v2 = _paired("questions_v2.jsonl")
    assert (v2["pairs"], v2["only_first"], v2["only_second"]) == (60, 2, 11)
    assert round(v2["p_value"], 3) == 0.022


def test_r128e_is_complete():
    args = [str(RUN_FILE), "--questions", str(EVAL / "questions_all.jsonl"), "--repeats", "2"]
    assert check_run.main(args) == 0
