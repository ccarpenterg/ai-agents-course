# Course FAQ

## How do I install the environment?

Run `uv sync` from the project root to create `.venv` with the core
dependencies, then `uv sync --group notebooks` to also install the Jupyter
kernel and browser interfaces. Use `uv run python ...` for scripts, or
activate the venv with `source .venv/bin/activate` and call `python`
directly.

## Where do API keys go?

Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` to a key from Google
AI Studio. The course default model is `gemini-3.8-flash`, overridable with
`GEMINI_MODEL`. `GEMINI_API_KEY` is accepted as an alias. Never commit
`.env`; it is gitignored.

## Do the notebooks work without a key?

Yes. With no Google key, every `get_model()` helper falls back to a fake
chat model with canned responses, so all Module 0 and Module 1 notebooks
run offline. Live calls only happen when a key is present.

## How are exercises organized?

Each lesson has a Markdown lecture, a companion notebook demo, a plain
Python exercise starter with TODOs, and a visible solution in `solutions/`.
Try the exercise before looking at its solution.
