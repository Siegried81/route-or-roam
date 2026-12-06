"""eval.check_run: complete, short, duplicated and wrong-provider files (offline)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import check_run  # noqa: E402


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def _rows(n, provider="groq"):
    return [{"system": "workflow", "qid": f"q{i}", "repeat": 0, "provider": provider} for i in range(n)]


def test_complete_file_passes(tmp_path):
    assert check_run.main([str(_write(tmp_path / "a.jsonl", _rows(4))), "--expected", "4"]) == 0


def test_short_file_fails(tmp_path):
    assert check_run.main([str(_write(tmp_path / "a.jsonl", _rows(3))), "--expected", "4"]) == 1


def test_duplicate_fails_even_at_the_right_count(tmp_path):
    rows = _rows(3) + [_rows(3)[0]]
    ok, line = check_run.check(_write(tmp_path / "a.jsonl", rows), 4)
    assert not ok and "duplicates=1" in line


def test_other_provider_fails(tmp_path):
    rows = _rows(3) + _rows(1, "ollama")[:0] + [{"system": "agent", "qid": "z", "repeat": 0, "provider": "ollama"}]
    assert not check_run.check(_write(tmp_path / "a.jsonl", rows), 4)[0]


def test_expected_provider_can_be_changed(tmp_path):
    path = _write(tmp_path / "a.jsonl", _rows(2, "ollama"))
    assert check_run.main([str(path), "--expected", "2"]) == 1
    assert check_run.main([str(path), "--expected", "2", "--provider", "ollama"]) == 0


def test_answers_to_another_questions_file_are_not_complete(tmp_path):
    rows = [{**r, "questions_sha256": "a" * 64} for r in _rows(2)]
    path = _write(tmp_path / "a.jsonl", rows)
    assert check_run.check(path, 2, questions_sha="a" * 64)[0]
    ok, line = check_run.check(path, 2, questions_sha="b" * 64)
    assert not ok and "other questions file" in line
    rows[1]["questions_sha256"] = "c" * 64  # one file, two question sets
    assert not check_run.check(_write(tmp_path / "b.jsonl", rows), 2)[0]


def test_main_compares_with_the_questions_file_and_ignores_line_endings(tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_bytes(b'{"id": "q0"}\r\n{"id": "q1"}\r\n')
    from eval.run_compare import questions_sha256

    sha = questions_sha256(q)
    path = _write(tmp_path / "a.jsonl", [{**r, "questions_sha256": sha} for r in _rows(2)])
    assert check_run.main([str(path), "--questions", str(q), "--expected", "2"]) == 0
    q.write_bytes(b'{"id": "q0"}\n{"id": "q2"}\n')
    assert check_run.main([str(path), "--questions", str(q), "--expected", "2"]) == 1
    # --expected alone names no questions file: the default one is not compared.
    assert check_run.main([str(path), "--expected", "2"]) == 0


def test_a_raw_crlf_hash_stored_before_the_fold_still_matches(tmp_path):
    import hashlib

    q = tmp_path / "q.jsonl"
    q.write_bytes(b'{"id": "q0"}\r\n{"id": "q1"}\r\n')
    raw = hashlib.sha256(q.read_bytes()).hexdigest()
    path = _write(tmp_path / "a.jsonl", [{**r, "questions_sha256": raw} for r in _rows(2)])
    assert check_run.main([str(path), "--questions", str(q), "--expected", "2"]) == 0
    # A run resumed across the fold holds both hashes of one file: --questions settles it.
    from eval.run_compare import questions_sha256

    rows = _rows(2)
    mixed = _write(tmp_path / "m.jsonl", [{**rows[0], "questions_sha256": raw},
                                          {**rows[1], "questions_sha256": questions_sha256(q)}])
    assert check_run.main([str(mixed), "--questions", str(q), "--expected", "2"]) == 0
    ok, line = check_run.check(mixed, 2)
    assert not ok and "pass --questions" in line


def test_a_missing_questions_file_is_a_usage_error_not_a_traceback(tmp_path, capsys):
    import pytest

    path = _write(tmp_path / "a.jsonl", _rows(2))
    with pytest.raises(SystemExit):
        check_run.main([str(path), "--expected", "2", "--questions", str(tmp_path / "gone.jsonl")])
    assert "questions file not found" in capsys.readouterr().err


def test_a_missing_runs_file_is_a_usage_error_not_a_traceback(tmp_path, capsys):
    import pytest

    with pytest.raises(SystemExit):
        check_run.main([str(tmp_path / "gone.jsonl"), "--expected", "2"])
    assert "runs file not found" in capsys.readouterr().err
