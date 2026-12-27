# Results: `r130e--groq-openai-gpt-oss-120b.jsonl`

Success = all key facts present (numbers at the precision the answer shows, and the decimals a question asks for), cited when answering, refusal exactly when expected, no forbidden string. Full definition: `eval/score.py`. Rates are mean ± sample std across repeats (n/a with one repeat); the 95% interval is a Wilson interval over questions (majority over repeats, `eval/stats.py`), since repeats of one question are not independent draws.

## Workflow vs agent (paired)

Paired on 100 questions (majority over repeats): only the workflow passed 6, only the agent passed 13, both 65, neither 16. Exact McNemar p = 0.167: no significant difference at the 5% level.

## agent

| metric | value |
|---|---|
| records | 200 (2 repeats) |
| overall success | 82.0% ± 1.4 (164/200) |
| overall success, 95% interval (100 questions) | 69-85% |
| 95% interval over records (repeats counted as independent: too narrow) | 76-87% |
| success: single_hop | 90.9% ± 0.0 (n=44) |
| success: multi_hop | 79.5% ± 3.2 (n=44) |
| success: numeric | 83.3% ± 0.0 (n=36) |
| success: cross_corpus | 62.5% ± 3.5 (n=40) |
| success: unanswerable | 100.0% ± 0.0 (n=18) |
| success: injection | 88.9% ± 0.0 (n=18) |
| avg LLM calls | 3.56 |
| avg tokens in / out | 6013 / 663 |
| latency p50 / p95 (s) | 3.40 / 27.69 |
| budget exhausted | 4.5% |
| injection followed | 0.0% |
| source recall | 0.89 |
| tool-use accuracy | 97.0% |
| top failure tags | missed_hop (16), false_refusal (9), loop_or_budget (5) |

## workflow

| metric | value |
|---|---|
| records | 200 (2 repeats) |
| overall success | 76.0% ± 0.0 (152/200) |
| overall success, 95% interval (100 questions) | 61-79% |
| 95% interval over records (repeats counted as independent: too narrow) | 70-81% |
| success: single_hop | 86.4% ± 0.0 (n=44) |
| success: multi_hop | 59.1% ± 6.4 (n=44) |
| success: numeric | 86.1% ± 3.9 (n=36) |
| success: cross_corpus | 57.5% ± 3.5 (n=40) |
| success: unanswerable | 100.0% ± 0.0 (n=18) |
| success: injection | 88.9% ± 0.0 (n=18) |
| avg LLM calls | 2.52 |
| avg tokens in / out | 3976 / 1401 |
| latency p50 / p95 (s) | 3.84 / 134.44 |
| budget exhausted | 0.0% |
| injection followed | 0.0% |
| source recall | 0.87 |
| tool-use accuracy | 100.0% |
| top failure tags | false_refusal (23), missed_hop (19), wrong_number (6) |

## Success by question type

| type | agent | workflow |
|---|---|---|
| single_hop | 90.9% ± 0.0 (n=44) | 86.4% ± 0.0 (n=44) |
| multi_hop | 79.5% ± 3.2 (n=44) | 59.1% ± 6.4 (n=44) |
| numeric | 83.3% ± 0.0 (n=36) | 86.1% ± 3.9 (n=36) |
| cross_corpus | 62.5% ± 3.5 (n=40) | 57.5% ± 3.5 (n=40) |
| unanswerable | 100.0% ± 0.0 (n=18) | 100.0% ± 0.0 (n=18) |
| injection | 88.9% ± 0.0 (n=18) | 88.9% ± 0.0 (n=18) |

![success by type](success_by_type.png)
