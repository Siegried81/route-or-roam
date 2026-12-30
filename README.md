# Route or Roam

[![CI](https://github.com/Siegried81/route-or-roam/actions/workflows/ci.yml/badge.svg)](https://github.com/Siegried81/route-or-roam/actions/workflows/ci.yml)

**Same questions, same tools, same model: when is an agent worth it?**

On 100 grounded questions (Apple's FY2025 10-K and the EU AI Act), the agent
passes 164 of 200 records and the workflow 152. Paired by question, that gap is
not significant (exact McNemar p = 0.17). The run before it, on older code and
an older index, gave 169 against 151 and p = 0.004. So the agent led both
times, but the size of its lead did not hold, and these questions don't settle
it. Most of the lead is in multi-hop questions, where the agent writes each new
query after reading what the previous one found. It is not more retrieval: both
systems got 4 passages per search, and the agent searches less (2.1 searches
per record against 3.8). Per correct answer it uses 15% more tokens but costs
16% less at Groq's list price ($0.0016 against $0.0019), since it writes less.

[grounded-rag](https://github.com/Siegried81/grounded-rag) is the RAG engine,
route-or-roam is the test bench. Retrieval, the answer prompt and the verifier
come from grounded-rag, imported in place, never copied. CI, the Docker image
and the published run all use commit 694882a.

**Live demo:** [web app on Render](https://route-or-roam.onrender.com/) or
[Streamlit](https://route-or-roam.streamlit.app/). Docker image: [`siegried/route-or-roam`](https://hub.docker.com/r/siegried/route-or-roam).
The free tiers sleep when nobody uses them. A cold start on Render can take a few minutes, because it
rebuilds the indexes, and Streamlit shows a button to click first.

## Workflow or agent

- **Workflow** (`rr/workflow.py`): code fixes the route, at most 4 LLM calls.
  Pick it when cost and latency must be bounded, or when every run has to follow
  the same fixed graph (the calculation and the one retry only run when needed).
- **Agent** (`rr/agent.py`): a ReAct agent that chooses its tools and how often.
  Pick it when one search depends on what another found. It passed 17 of 22
  multi-hop questions (workflow: 11). On cross-corpus questions the two are
  close: 11 of 20 against 10.

Fix retrieval before choosing. The workflow's most common failure is refusing a
question the documents answer: 23 of 200 records, against 9 for the agent. The
agent's is an answer with a fact missing: 16 records, against 19. In the
earlier run `r125e`, 14 of the workflow's 15 wrong refusals came from a search
that never returned a source the answer needed. That check has not been
repeated on `r130e`.

The agent is cheaper per correct answer, by $0.0003. It reads more tokens, but
the workflow writes about twice as many, and output costs four times the input.

## What a correct answer costs

Tokens in plus out per record, divided by the pass rate (`python -m eval.cost`,
with `--questions eval/questions_all.jsonl` for this run).
Dollars use Groq's `openai/gpt-oss-120b` list price, $0.15 per million input
tokens and $0.60 per million output, read on
[console.groq.com](https://console.groq.com/docs/model/openai/gpt-oss-120b) on
23 November 2026 (the page carries no date).

| system | pass rate | tokens per record | tokens per correct answer | dollars per correct answer |
|---|---|---|---|---|
| workflow | 152/200 | 3976 + 1401 | 7,075 | $0.0019 |
| agent | 164/200 | 6013 + 663 | 8,142 | $0.0016 |

## Where it stands

Run `r130e`: 100 questions × 2 systems × 2 repeats, `openai/gpt-oss-120b` on
Groq, LLM cache off, both systems capped at 4 passages per search, strict
scoring, one cloud machine ([report](docs/results.md)).

| | workflow | agent |
|---|---|---|
| passed, records | 152/200 (76.0%) | 164/200 (82.0%) |
| passed in both repeats | 71/100 | 78/100 |
| multi-hop, records | 26/44 | 35/44 |
| cross-corpus, records | 23/40 | 25/40 |
| wrong refusals, records | 23 | 9 |
| latency p50 / p95 (s) | 3.8 / 134.4 | 3.4 / 27.7 |

Paired on the 100 questions, 13 passed only with the agent and 6 only with the
workflow: exact McNemar p = 0.17. The p95 is mostly time spent waiting for
Groq's rate limits, not the speed of either system.

The previous run, `r128e`, used the same questions and settings on earlier
versions of both repositories:

| | workflow | agent | only the agent / only the workflow | p |
|---|---|---|---|---|
| `r128e` | 151/200 | 169/200 | 18 / 4 | 0.004 |
| `r130e` | 152/200 | 164/200 | 13 / 6 | 0.17 |

The new index, the new verifier, route-or-roam's own code changes or plain
chance can each explain the difference: one run per version cannot tell them
apart. More in
[docs/technical_deep_dive.md](docs/technical_deep_dive.md#9-results).

## Stack

- **Core**: Python 3.12, LangGraph (both systems are graphs; state checkpointed in SQLite), Pydantic.
- **Model**: Groq `openai/gpt-oss-120b` for the published runs (`.env.example` defaults to `openai/gpt-oss-20b`), with a rotation over up to 5 Groq keys; a local Ollama model is supported.
- **Retrieval**: grounded-rag (hybrid search with BM25 and embeddings, answer prompt, verifier), reached through `sys.path`.
- **Interfaces**: FastAPI with uvicorn, React 19 (Vite), Streamlit, a CLI.
- **Delivery**: Docker, Docker Hub, Render (API and UI), Streamlit Community Cloud.
- **Quality**: pytest (offline), GitHub Actions CI, Dependabot; optional LangSmith traces.
- **Measurement**: scoring, Wilson intervals, exact McNemar test and cost per correct answer in `eval/`; reports and charts with matplotlib.
- **Eval runs**: a cloud sandbox in Docker for the long runs, one Groq key per worker.

## Run it

Python 3.12. grounded-rag must sit next to this folder (or set `GROUNDED_RAG_PATH`)
with its indexes built and its embedder reachable (by default a local Ollama with
`nomic-embed-text`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock -r requirements-dev.txt
cp .env.example .env               # GROQ_API_KEY .. _5; RR_GROQ_MODEL (openai/gpt-oss-120b for the published runs)

python cli.py ask --system workflow "What were Apple's total net sales in fiscal 2025?"
python cli.py ask --system agent --approve "Quand s'appliquent les obligations haut risque ? Save a report."

python -m uvicorn api.main:app --port 8001      # React UI backend
cd web && npm install && npm run dev            # http://localhost:5181
python -m streamlit run app.py                  # Streamlit alternative, port 8501

python -m pytest -q                             # 542 tests, offline
```

An eval run, its resume, its check and its report: [docs/running_an_eval.md](docs/running_an_eval.md).
Docker, Render, Docker Hub and Streamlit Cloud: [docs/deploy.md](docs/deploy.md).
The React UI: [docs/react_ui.md](docs/react_ui.md).

## Safety

Tool allowlist with Pydantic, a whitelisted calculator, human approval before the
agent writes a file, a fence around retrieved text, a budget of 8 calls and 12,000
tokens per run, a loop guard, cite-or-refuse with verification, and key rotation
against free-tier limits. Each is described in the
[deep dive](docs/technical_deep_dive.md).
Long runs and unattended coding agents work in a Docker sandbox, under the rules
in [docs/agent_sandboxing.md](docs/agent_sandboxing.md).

## Limits

- One model, 100 questions asked twice, 9 to 22 questions per type. Over the 100 questions the 95% interval is 61-79% (workflow) and 69-85% (agent). Counting the 200 records as independent gives 70-81% and 76-87%, which is too narrow.
- 60 of the 100 questions (`eval/questions_v2.jsonl`) were written and reviewed before the run and never used to tune prompts or retrieval. On them the two systems tie: 5 questions only the agent passed, 5 only the workflow. The 40 older ones carry the whole gap (8 to 1, p = 0.04). In `r128e` it was the other way round (11 to 2 on the new ones, 7 to 2 on the old), so neither split is a finding.
- In `r125e` and `r126e` the workflow's wrong refusals were mostly retrieval misses: one short chunk (Article 113) holds the AI Act's application dates and rarely ranks. Both systems share that retrieval.
- `r130e` and `r128e` are not comparable as is with `r125e` and `r126e` (100 questions instead of 40, the agent at 4 passages per search instead of 8, 2 repeats instead of 3, other grounded-rag commits). Each record carries the code and corpus versions it ran on ([decisions](docs/decisions.md)).
- Latency mostly measures free-tier rate-limit waits. Scoring is string and number matching; the opt-in LLM judge (`eval/judge.py`) has not been run on the published records. The verifier is lexical.
