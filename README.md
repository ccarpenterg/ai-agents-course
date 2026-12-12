# AI Agents Course — LangChain, LangGraph & CrewAI

A Python course for developers who are already fluent in Python and new to
LLM agents. Lectures are Markdown, demos are Jupyter notebooks you run
alongside each lecture, and exercises are plain Python files.

**Learning flow for every lesson:** read the lecture → run the notebook →
do the exercise → compare with the solution.

## Prerequisites

- Python 3.12+ (the project pins `>=3.12,<3.14`; `uv` will provide an interpreter)
- Comfort with functions, classes, and virtual environments
- A Google AI Studio API key for live Gemini examples (every Module 0
  notebook/exercise also runs offline with a fake model if no key is set)

## Setup

```bash
uv sync                          # core environment (LangChain, LangGraph)
uv sync --group notebooks        # + Jupyter kernel support for the notebooks
cp .env.example .env             # then add your GOOGLE_API_KEY
```

Open any notebook in VS Code and select the `.venv` kernel
(`Python 3.12+` / `.venv/bin/python`).

## Course map

| Module | Topics | Status |
|---|---|---|
| 0. Foundations | Setup, chat models/messages/streaming, prompts & structured output | ✅ Built |
| 1. LangChain core | LCEL runnables, tools & the manual tool-calling loop, embeddings/vector stores, RAG, built-in agent, context/memory strategies | Planned |
| 2. LangGraph core | State/nodes/edges, tool-calling agent, routing/loops/retries, checkpointing, human-in-the-loop, streaming/async, subgraphs | Planned |
| 3. Advanced patterns | Supervisor/router multi-agent, specialists & handoffs, reflection loops, long-term memory, replay/durability | Planned |
| 4. CrewAI in comparison | Sequential crews, custom tools & structured outputs, hierarchical crews; when to choose CrewAI vs LangGraph | Planned |
| 5. Production & capstone | Testing with fake models, observability/evals, serving with FastAPI, capstone (LangGraph research assistant) | Planned |

## Module 0 — Foundations

| # | Lecture | Notebook | Exercise | Solution |
|---|---|---|---|---|
| 1 | [Setup & environment](lectures/01-setup-and-environment.md) | [notebooks/01-setup-check.ipynb](notebooks/01-setup-check.ipynb) | [exercises/01_setup.py](exercises/01_setup.py) | [solutions/01_setup.py](solutions/01_setup.py) |
| 2 | [Chat models, messages & streaming](lectures/02-chat-models-messages-streaming.md) | [notebooks/02-chat-models.ipynb](notebooks/02-chat-models.ipynb) | [exercises/02_chat_models.py](exercises/02_chat_models.py) | [solutions/02_chat_models.py](solutions/02_chat_models.py) |
| 3 | [Prompts & structured output](lectures/03-prompts-and-structured-output.md) | [notebooks/03-prompts-and-structured-output.ipynb](notebooks/03-prompts-and-structured-output.ipynb) | [exercises/03_structured_output.py](exercises/03_structured_output.py) | [solutions/03_structured_output.py](solutions/03_structured_output.py) |

## Conventions

- **Model access:** examples call `init_chat_model(...)` with the model name
  from `GEMINI_MODEL` (default `gemini-3.8-flash`) and
  `model_provider="google_genai"` — the course defaults to Gemini.
  `GOOGLE_API_KEY` is the canonical key env var (`GEMINI_API_KEY` is also
  recognized). Swap providers by changing the env vars and provider argument.
- **Offline fallback:** with no Google key, `get_model()` returns LangChain's
  `FakeListChatModel` with canned responses. Every notebook and solution runs
  key-free; lectures point out where behavior differs live.
- **Costs:** live demos use short prompts (the default Gemini model uses
  fixed sampling defaults). Control-flow lessons later use fake models so
  you are not paying to test graph logic.
- **Outputs:** notebook outputs are stripped. Run a cell to see its result;
  the lecture states what to expect.

## Running exercises

```bash
uv run python exercises/01_setup.py
uv run python solutions/01_setup.py   # peek only after you have tried
```
