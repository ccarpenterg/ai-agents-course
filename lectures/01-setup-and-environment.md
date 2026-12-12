# 01 — Setup & environment

**Goals**

- Create the course environment with `uv` and understand what each dependency group is for.
- Configure secrets with `.env` — and never commit them.
- Verify your setup by running the companion notebook and exercise.

**Prerequisites:** Python 3.12+ installed (or `uv`, which can provide it). No prior LLM-framework experience assumed.

> Companion notebook: [`notebooks/01-setup-check.ipynb`](../notebooks/01-setup-check.ipynb) ·
> Exercise: [`exercises/01_setup.py`](../exercises/01_setup.py) ·
> Solution: [`solutions/01_setup.py`](../solutions/01_setup.py)

## Why `uv` and a lockfile?

Agent frameworks move fast. The course pins exact versions in `uv.lock`, so
"works on my machine" doesn't depend on when you installed it. The direct
dependencies live in `pyproject.toml`:

```toml
requires-python = ">=3.12,<3.14"   # capped: avoid bleeding-edge interpreters

[project]
dependencies = [
    "langchain",
    "langchain-google-genai",
    "langgraph",
    "pydantic",
    "python-dotenv",
]

[dependency-groups]
dev = ["pytest", "ruff"]                      # lint + tests
notebooks = ["ipykernel", "nbconvert", "nbformat"]  # notebook kernel/tooling
crewai = ["crewai"]                           # added in Module 4 only
```

Notes:

- **LangChain + LangGraph are core from day one**, even though Module 0 only
  touches LangChain basics. One environment for the whole course beats
  re-installing per module.
- **CrewAI is deliberately isolated** in its own dependency group. It pulls a
  heavy tree and evolves quickly; grouping it means a CrewAI version bump can
  never break the LangGraph modules.
- Python is capped below 3.14. Very new interpreters routinely lag framework
  support (Pydantic alone emits compatibility warnings on 3.14 today).

## Create the environment

```bash
uv sync                        # core + dev groups
uv sync --group notebooks      # additionally: notebook kernel support
cp .env.example .env           # then edit .env
```

`uv sync` creates `.venv/` in the project root. Everything after that runs
through `uv run ...` or with `.venv` activated — never the system Python.

## Secrets: `.env`, never code, never git

```bash
# .env  (gitignored — see .gitignore)
GOOGLE_API_KEY=your-google-ai-studio-key
GEMINI_MODEL=gemini-3.8-flash
```

Three rules that will save you pain in production later:

1. **Code reads env vars; it never contains keys.** Every example in this
   course loads configuration through `python-dotenv` (`load_dotenv()`) and
   `os.getenv(...)`.
2. **`.env` is gitignored** from the first commit. Check with `git status`
   before your first commit; a leaked key is a leaked bill.
3. **Print presence, never value.** Debugging scripts report
   `GOOGLE_API_KEY set: True` — not the key. You will see this pattern in
   every setup cell of this course.

The model name is also configuration (`GEMINI_MODEL`), not a literal buried
in code. The course default is a Flash-tier Gemini model
(`gemini-3.8-flash`); change `GEMINI_MODEL` to any Gemini chat model your key
can access. Provider swaps use LangChain's
`init_chat_model(model, model_provider=...)` — you'll write that in the next
lesson. (Google's libraries accept either `GOOGLE_API_KEY` or its alias
`GEMINI_API_KEY`; the course standardizes on `GOOGLE_API_KEY`, and the
`get_model()` helpers check both.)

## Kernels: making notebooks use *this* environment

In VS Code: open a notebook → **Select Kernel** → choose the interpreter
under this project's `.venv`. The `notebooks` dependency group installs
`ipykernel`, which registers that environment as a kernel. If a notebook
fails with `ModuleNotFoundError: langchain`, you have almost certainly
selected the wrong kernel (or a system kernel), not a broken install.

## Cost literacy (30 seconds now, saves money later)

LLM APIs bill per token, per call. Three habits this course uses everywhere:

- **Cheap model by default.** Control-flow and formatting lessons don't need
  a frontier model. Treat the expensive model as a deliberate upgrade.
- **Low-variance settings for demos/extraction.** The default Gemini model
  uses fixed sampling defaults (it ignores `temperature` — passing it only
  earns a warning), which keeps outputs reproducible enough to teach with
  (not *deterministic* — providers don't guarantee that).
- **Fake models for logic tests.** `FakeListChatModel` returns canned
  responses with zero API spend. From Module 2 onward, most graph/control
  flow is exercised against fakes; real calls are reserved for where model
  behavior is the point.

## Verify it

```bash
uv run python exercises/01_setup.py    # your build of the env check
uv run python solutions/01_setup.py    # reference version
```

Expected shape of the output (values will vary):

```text
Python:        3.13.x (>=3.12 required)
GOOGLE_API_KEY present: True/False
GEMINI_MODEL:  gemini-3.8-flash
langchain:     1.x
langgraph:     1.x
pydantic:      2.x
```

`False` for the key is fine for Module 0 — the fake-model fallback covers
every demo. Add a key whenever you want live answers.

## Pitfalls

- **`uv sync` vs `pip install`:** mixing a manual `pip` install into `.venv`
  creates drift the lockfile doesn't know about. Change dependencies in
  `pyproject.toml` / dependency groups, then re-sync.
- **Committing `.env`:** `.gitignore` covers it, but verify before first commit.
- **Wrong kernel:** the #1 notebook failure. Check the kernel label in the
  top-right of the notebook before debugging code.

## Checkpoint questions

1. Why is CrewAI in a separate dependency group instead of a normal dependency?
2. What three things does the course print about your API key in setup cells — and what does it deliberately never print?
3. When would you reach for `FakeListChatModel` instead of a live model?

## Next

[02 — Chat models, messages & streaming](02-chat-models-messages-streaming.md)
