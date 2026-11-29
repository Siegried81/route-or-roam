"""Check whether an eval runs file is complete.

Exit 0 only when the file has the expected number of records, no (system, qid,
repeat) appears twice and every record came from the expected provider. A
wrapper that restarts an interrupted run can loop until this passes, so a
duplicate or a silent provider fallback keeps a run from being called finished.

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

from eval.run_compare import QUESTIONS_PATH


def check(path: Path, expected: int, provider: str = "groq") -> tuple[bool, str]:
    """Return (complete, one-line summary) for the runs file at ``path``."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = Counter((r["system"], r["qid"], r["repeat"]) for r in rows)
    dupes = [k for k, n in keys.items() if n > 1]
    providers = Counter(r.get("provider") for r in rows)
    line = f"records={len(rows)}/{expected} duplicates={len(dupes)} providers={dict(providers)}"
    if dupes:
        line += f" duplicate keys: {dupes[:10]}"
    return len(rows) == expected and not dupes and set(providers) == {provider}, line


def expected_from_questions(path: Path, repeats: int = 3, systems: int = 2) -> int:
    """Records a complete run over the questions file at ``path`` holds."""
    n = sum(1 for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())
    return n * systems * repeats


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; the exit code is 0 only for a complete, clean file."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs_file", type=Path)
    p.add_argument("--expected", type=int, default=None,
                   help="Records expected (default: derived from the questions file).")
    p.add_argument("--questions", type=Path, default=QUESTIONS_PATH,
                   help="Questions file the run used (default: $RR_QUESTIONS, else eval/questions.jsonl): "
                        "expected = questions x 2 systems x --repeats.")
    p.add_argument("--repeats", type=int, default=3, help="Repeats per question.")
    p.add_argument("--provider", default="groq")
    args = p.parse_args(argv)
    expected = args.expected if args.expected is not None else expected_from_questions(args.questions, args.repeats)
    ok, line = check(args.runs_file, expected, args.provider)
    print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
