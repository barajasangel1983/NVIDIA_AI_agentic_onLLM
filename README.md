# Project 7 — Agentic AI on LLMs

Working repo for NVIDIA's **"Building Agentic AI Applications with Large Language Models"** DLI course, adapted to
run fully locally against [Ollama](https://ollama.com/) instead of the NVIDIA-hosted DLI endpoints, plus a reusable
`src/` agent framework distilled out of the course notebooks.

## Local model stack

The course notebooks originally targeted NVIDIA-hosted endpoints (`ChatNVIDIA`, `NVIDIARerank`,
`NVIDIAEmbeddings`, an `lg_viz` visualization sidecar, and course-only helper packages like `ddg_cache`). This repo
instead runs everything locally:

| Purpose | Original (DLI) | Local (this repo) |
|---|---|---|
| Chat LLM | `ChatNVIDIA` | `ChatOpenAI` via Ollama's OpenAI-compatible API (`qwen3:8b`) |
| Embeddings | `NVIDIAEmbeddings` | `OllamaEmbeddings` (`nomic-embed-text`) |
| Reranker | `NVIDIARerank` | `sentence-transformers` `CrossEncoder` (`BAAI/bge-reranker-base`) |
| Web search | `ddg_cache` (course-only) | `ddgs` (`DDGS().text(...)`) directly |
| Graph streaming viz | `stream_from_app` → `lg_viz:3002` | local `app.stream()` loop, no external service |

Start Ollama and make sure both models are pulled before running anything:

```
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

Model/endpoint defaults live in `src/config.py` and can be overridden via `AGENTIC_*` environment variables or a
`.env` file (e.g. `AGENTIC_LLM_MODEL=qwen3:14b`).

## Repository layout

```
1_nvidia_course/     Original DLI course notebooks, as provided (NVIDIA endpoints, course_utils.py, sample data)
2_notebooks/         Same course notebooks, adapted to run locally against Ollama
3_Agentic Notebooks/ New notebooks rebuilt on top of src/ — the reusable framework in action
src/                 Reusable agentic framework distilled from the course notebooks (see below)
tests/               Pytest suite for the pure-logic pieces of src/ (no live LLM/network calls)
9_notes/             Personal companion notes/summaries for each course notebook
data/                Local data directory (empty scaffold)
requirements.txt     Pinned dependencies matching the local .venv
```

### `src/` — the reusable framework

Every notebook in `2_notebooks/` re-defines the same LLM client, prompts, schemas, tools, and LangGraph
plumbing inline. `src/` pulls those pieces out into an importable package so new notebooks (see
`3_Agentic Notebooks/`) can assemble agents instead of re-deriving them:

| Package | Contents |
|---|---|
| `src/config.py` | Central `Settings` (model, base URL, temperature, embedding/reranker model) via `pydantic-settings` |
| `src/models/` | `get_llm()` / `get_embeddings()` factories |
| `src/schemas/` | `AgentResponse` (persona routing), `Queries` (research planning), `SCHEMA_HINT` / `get_schema_hint` |
| `src/prompts/` | Reusable `ChatPromptTemplate` builders (persona prompt, context-grounded chat prompt) |
| `src/tools/` | `calculate`, `search_internet` / `search_knowledge`, `execute_python`, `random_choice`, `get_default_toolbank()` |
| `src/agents/` | `Agent` (persona wrapper: prompt → LLM → structured output → routing) and `build_react_agent()` (modern `create_agent()`, not the legacy `AgentExecutor`/ReAct pattern) |
| `src/graphs/` | `ChatState`, reusable nodes (`make_user_node`, `make_llm_node`, `make_router_node`), `build_chat_graph()`, and `stream_app` / `run_interactive_loop` (local streaming, no `lg_viz`) |
| `src/rag/` | CSV/text loaders, `CrossEncoderReranker`, `plan_queries` (query planning), `fulfill_queries` / `filter_retrieval` (merged web+semantic retrieval with global rerank) — the "Agentic RAG" pipeline |
| `src/memory/` | `get_checkpointer()`, `make_thread_config()` — thread-scoped conversation memory |
| `src/services/` | `ddgs_text_search` — DuckDuckGo web search wrapper |
| `src/utils/` | `chat_with_chain`/`print_history` (terminal chat loop), `batch_process`, `notebook_to_markdown`, `get_token_counter` |

There's no packaging/install step — notebooks reach `src/` the same way `course_utils.py` was imported:

```python
import sys
sys.path.append("..")   # repo root, from within a notebook folder

from src.models.llm import get_llm
from src.agents import Agent
```

CrewAI (`1t_crewai.ipynb`) is intentionally **not** part of `src/` — it's a different orchestration paradigm from
the LangGraph-based agents used everywhere else, kept as a standalone course exercise.

### Notebooks

- **`1_nvidia_course/`** — untouched originals, NVIDIA-hosted endpoints.
- **`2_notebooks/`** — the same course progression (basic chat → structured output → tools → LangGraph →
  personas → retriever/RAG), adapted cell-by-cell to run locally. Each still redefines its own LLM/prompts/tools
  inline, matching how the course teaches the concepts incrementally.
- **`3_Agentic Notebooks/`** — new notebooks that assemble the same workflows by importing from `src/` instead of
  redefining them, demonstrating the reusable framework end-to-end (e.g. `1_agentic_retriever.ipynb` rebuilds the
  Agentic RAG graph from `2_notebooks/4_retriever.ipynb` entirely out of `src.rag`, `src.graphs`, `src.prompts`,
  and `src.memory`).
- **`9_notes/`** — one Markdown companion note per notebook, capturing key concepts, local-adaptation gotchas, and
  enterprise-pattern takeaways.

## Running tests

```
pip install -r requirements.txt
pytest tests/ -q
```

The test suite covers pure logic only (tool execution, schema validation, prompt construction, retrieval
merging) — nothing that requires a live LLM call, so it runs without Ollama.
