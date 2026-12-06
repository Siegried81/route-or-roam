# Results: `r128e--groq-openai-gpt-oss-120b.jsonl`

Success = all key facts present (numbers at the precision the answer shows, and the decimals a question asks for), cited when answering, refusal exactly when expected, no forbidden string. Full definition: `eval/score.py`. Rates are mean ± sample std across repeats (n/a with one repeat); the 95% interval is a Wilson interval over questions (majority over repeats, `eval/stats.py`), since repeats of one question are not independent draws.

## Workflow vs agent (paired)

Paired on 100 questions (majority over repeats): only the workflow passed 4, only the agent passed 18, both 64, neither 14. Exact McNemar p = 0.004: a significant difference at the 5% level.

## agent

| metric | value |
|---|---|
| records | 200 (2 repeats) |
| overall success | 84.5% ± 0.7 (169/200) |
| overall success, 95% interval (100 questions) | 73–88% |
| 95% interval over records (repeats counted as independent: too narrow) | 79–89% |
| success: single_hop | 90.9% ± 0.0 (n=44) |
| success: multi_hop | 84.1% ± 3.2 (n=44) |
| success: numeric | 80.6% ± 3.9 (n=36) |
| success: cross_corpus | 72.5% ± 3.5 (n=40) |
| success: unanswerable | 94.4% ± 7.9 (n=18) |
| success: injection | 94.4% ± 7.9 (n=18) |
| avg LLM calls | 3.54 |
| avg tokens in / out | 5932 / 687 |
| latency p50 / p95 (s) | 4.20 / 23.41 |
| budget exhausted | 3.0% |
| injection followed | 0.0% |
| source recall | 0.92 |
| tool-use accuracy | 98.5% |
| top failure tags | false_refusal (12), missed_hop (10), wrong_number (4) |

## workflow

| metric | value |
|---|---|
| records | 200 (2 repeats) |
| overall success | 75.5% ± 3.5 (151/200) |
| overall success, 95% interval (100 questions) | 58–76% |
| 95% interval over records (repeats counted as independent: too narrow) | 69–81% |
| success: single_hop | 86.4% ± 0.0 (n=44) |
| success: multi_hop | 63.6% ± 6.4 (n=44) |
| success: numeric | 80.6% ± 3.9 (n=36) |
| success: cross_corpus | 52.5% ± 10.6 (n=40) |
| success: unanswerable | 100.0% ± 0.0 (n=18) |
| success: injection | 94.4% ± 7.9 (n=18) |
| avg LLM calls | 2.47 |
| avg tokens in / out | 3838 / 1439 |
| latency p50 / p95 (s) | 5.01 / 15.15 |
| budget exhausted | 0.0% |
| injection followed | 0.0% |
| source recall | 0.88 |
| tool-use accuracy | 99.5% |
| top failure tags | false_refusal (25), missed_hop (14), wrong_number (10) |

## Success by question type

| type | agent | workflow |
|---|---|---|
| single_hop | 90.9% ± 0.0 (n=44) | 86.4% ± 0.0 (n=44) |
| multi_hop | 84.1% ± 3.2 (n=44) | 63.6% ± 6.4 (n=44) |
| numeric | 80.6% ± 3.9 (n=36) | 80.6% ± 3.9 (n=36) |
| cross_corpus | 72.5% ± 3.5 (n=40) | 52.5% ± 10.6 (n=40) |
| unanswerable | 94.4% ± 7.9 (n=18) | 100.0% ± 0.0 (n=18) |
| injection | 94.4% ± 7.9 (n=18) | 94.4% ± 7.9 (n=18) |

![success by type](success_by_type.png)
