"""Check whether an eval runs file is complete.

Exit 0 only when the file has the expected number of records, no (system, qid,
repeat) appears twice, every record came from the expected provider and every
record that stores a ``questions_sha256`` stores the hash of the questions file
(records written before that hash existed carry none and are not checked). A
wrapper that restarts an interrupted run can loop until this passes, so a
duplicate, a silent provider fallback or answers to an edited questions file
keep a run from being called finished.

    python -m eval.check_run runs/r1.jsonl [--provider groq]
    python -m eval.check_run runs/r1.jsonl --questions eval/questions_all.jsonl --repeats 2

The expected count is always derived from a questions file (questions x 2
systems x ``--repeats``, 3 by default), never a fixed number: ``--questions``,
else the file the other eval tools use (``$RR_QUESTIONS``, else
eval/questions.jsonl, 40 questions, so 240 records). A fixed 240 called a
complete 100-question run incomplete. ``--expected`` wins over all of it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from eval.run_compare import QUESTIONS_PATH, made_with, questions_hashes


def check(path: Path, expected: int, provider: str = "groq",
          questions_sha: str | set[str] | None = None) -> tuple[bool, str]:
    """Return (complete, one-line summary) for the runs file at ``path``.

    ``questions_sha`` is the hash (or the set from `questions_hashes`) of the
    questions file the run should have used; None skips the comparison but a
    file mixing two hashes still fails.
    """
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = Counter((r["system"], r["qid"], r["repeat"]) for r in rows)
    dupes = [k for k, n in keys.items() if n > 1]
    providers = Counter(r.get("provider") for r in rows)
    hashes = {r["questions_sha256"] for r in rows if r.get("questions_sha256")}
    accepted = {questions_sha} if isinstance(questions_sha, str) else set(questions_sha or ())
    wrong = hashes - accepted if accepted else (hashes if len(hashes) > 1 else set())
    line = f"records={len(rows)}/{expected} duplicates={len(dupes)} providers={dict(providers)}"
    if dupes:
        line += f" duplicate keys: {dupes[:10]}"
    if wrong:
        line += f" other questions file: sha256 {', '.join(sorted(h[:12] for h in wrong))}{made_with(wrong)}"
        if not accepted:
            # Two hashes can be one file before and after CRLF folding; only
            # the questions file can tell.
            line += " (pass --questions to check them against the file the run used)"
    return len(rows) == expected and not dupes and set(providers) == {provider} and not wrong, line


def expected_from_questions(path: Path, repeats: int = 3, systems: int = 2) -> int:
    """Records a complete run over the questions file at ``path`` holds."""
    n = sum(1 for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())
    return n * systems * repeats


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; the exit code is 0 only for a complete, clean file."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs_file", type=Path)
    p.add_argument("--expected", type=int, default=None,
                   help="Records expected (default: derived from the questions file). Without "
                        "--questions, no questions hash is compared.")
    p.add_argument("--questions", type=Path, default=None,
                   help="Questions file the run used (default: $RR_QUESTIONS, else eval/questions.jsonl, "
                        "unless --expected is given): expected = questions x 2 systems x --repeats, and "
                        "the records' questions_sha256 must match it.")
    p.add_argument("--repeats", type=int, default=3, help="Repeats per question.")
    p.add_argument("--provider", default="groq")
    args = p.parse_args(argv)
    if not args.runs_file.is_file():
        p.error(f"runs file not found: {args.runs_file}")
    # With --expected and no --questions, no questions file is named: only a
    # file mixing two question hashes fails, the default file is not compared.
    questions = args.questions or (None if args.expected is not None else QUESTIONS_PATH)
    if questions and not Path(questions).is_file():
        p.error(f"questions file not found: {questions}")
    expected = args.expected if args.expected is not None else expected_from_questions(questions, args.repeats)
    ok, line = check(args.runs_file, expected, args.provider, questions_hashes(questions) if questions else None)
    print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
