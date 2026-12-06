# Route or Roam

[![CI](https://github.com/Siegried81/route-or-roam/actions/workflows/ci.yml/badge.svg)](https://github.com/Siegried81/route-or-roam/actions/workflows/ci.yml)

**Same questions, same tools, same model: when is an agent worth it?**

On 100 grounded questions (Apple's FY2025 10-K and the EU AI Act), the agent
passes 169 of 200 records and the workflow 151. Paired by question the gap is
significant (exact McNemar p = 0.004), and it is concentrated in multi-hop and
cross-corpus questions. Both systems got 4 passages per search, and the agent
even searches less (2.0 searches per record against 3.7), so the lead is not
more retrieval: the agent writes each new query after reading what the
previous one found. Per correct answer it uses 12% more tokens, and at Groq's
list price about the same dollars ($0.0015 against $0.0019). Its slowest runs are slower: p95 latency 23 s against 15 s.

[grounded-rag](https://github.com/Siegried81/grounded-rag) is the RAG engine,
route-or-roam is the test bench. Retrieval, the answer prompt and the verifier
come from grounded-rag, imported in place, never copied. CI, the Docker image
and the published run all use commit 3b2de9f.

## Workflow or agent

- **Workflow** (`rr/workflow.py`): code fixes the route, at most 4 LLM calls. Pick it when cost and latency must be bounded, or when the process has to be strict and auditable.
- **Agent** (`rr/agent.py`): a ReAct agent that chooses its tools and how often. Pick it when questions cross several sources: cross-corpus questions passed 14/20 against 8/20, multi-hop 18/22 against 12/22.
- **Either way the search is the ceiling.** The workflow's most common failure is a wrong refusal of an answerable question (25 of its 200 records, 12 for the agent). In the earlier run `r125e`, replaying the searches showed that in 14 of 15 such refusals a source the answer needed never came back from retrieval; that replay is not repeated on `r128e` yet. Fix retrieval before choosing a design.
- In dollars the two cost about the same per correct answer ($0.0004 apart). The agent reads more tokens, the workflow writes about twice the output, and output costs four times the input.

In short: use the agent when a question needs a second search that depends on
what the first one found, and the workflow when cost and latency must stay
bounded. Neither replaces fixing retrieval.

## What a correct answer costs

Tokens in plus out per record, divided by the pass rate (`python -m eval.cost`).
Dollars use Groq's `openai/gpt-oss-120b` list price, $0.15 per million input
tokens and $0.60 per million output, read on
[console.groq.com](https://console.groq.com/docs/model/openai/gpt-oss-120b) on
23 November 2026 (the page carries no date).

| system | pass rate | tokens per record | tokens per correct answer | dollars per correct answer |
|---|---|---|---|---|
| workflow | 151/200 | 3838 + 1439 | 6,989 | $0.0019 |
| agent | 169/200 | 5932 + 687 | 7,833 | $0.0015 |

## Where it stands

Run `r128e`: 100 questions × 2 systems × 2 repeats, `openai/gpt-oss-120b` on
Groq, LLM cache off, both systems capped at 4 passages per search, strict
scoring, one cloud machine ([report](docs/results.md)).

| | workflow | agent |
|---|---|---|
| passed, records | 151/200 (75.5%) | 169/200 (84.5%) |
| passed in both repeats | 68/100 | 82/100 |
| multi-hop, records | 28/44 | 37/44 |
| cross-corpus, records | 21/40 | 29/40 |
| wrong refusals, records | 25 | 12 |
| latency p50 / p95 (s) | 5.0 / 15.2 | 4.2 / 23.4 |

Paired on the 100 questions, 18 passed only with the agent and 4 only with the
workflow: exact McNemar p = 0.004. The earlier 40-question runs could not show
a gap this size (`r125e` p = 0.125, `r126e` p = 0.625, with the agent at 8
passages per search). On the 40 old questions alone `r128e` points the same way
(7 questions only the agent passed, 2 only the workflow) but p = 0.18: too few
pairs to decide. Here the agent asks for 5 to 20 passages and gets 4
(`RR_MAX_SEARCH_K=4`), the cap the workflow has, so a wider window per search
is no longer part of the gap. More in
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

python -m pytest -q                             # 496 tests, offline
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

- Two repeats of 100 questions on one model, 9 to 22 questions per type. The 200 records of a system are 100 questions asked twice, not 200 independent draws; on the 100 questions the 95% interval is 58-76% (workflow) and 73-88% (agent). `docs/results.md` and the Results tab quote these; the narrower interval over records (69-81% and 79-89%) treats the 200 records as independent.
- 60 of the 100 questions (`eval/questions_v2.jsonl`) were written and reviewed before the run and never used to tune prompts or retrieval. On the 40 older ones alone the gap is not significant: workflow 26/40, agent 31/40, p = 0.18.
- Wrong refusals are mostly retrieval misses: one short chunk (Article 113) holds the AI Act's application dates and rarely ranks. Both systems share that retrieval.
- `r128e` is not comparable as is with `r125e` and `r126e` (100 questions instead of 40, the agent at 4 passages per search instead of 8, 2 repeats instead of 3, older grounded-rag commits). Each record carries the code and corpus versions it ran on ([decisions](docs/decisions.md)).
- Latency mostly measures free-tier rate-limit waits. Scoring is string and number matching; the opt-in LLM judge (`eval/judge.py`) has not been run on the published records. The verifier is lexical.
