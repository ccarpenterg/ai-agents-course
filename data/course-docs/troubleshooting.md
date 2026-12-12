# Troubleshooting

## "Kernel doesn't exist" in Jupyter

This error means the server that opened the notebook cannot find
the kernel named in the notebook metadata (usually `python3`). Kernel
specs belong to the environment that launched the server, not to the
notebook file. The most common causes are a stale browser tab reconnecting
to a dead kernel from a previous server, or opening the notebook through
a different Jupyter server that was already running on port 8888 from
another environment.

Fix: close old notebook tabs, launch the server from the activated
project venv on an explicit free port (for example
`jupyter notebook --port=8895`), open the exact URL it prints, and select
the `python3` kernel. Verify with `jupyter kernelspec list` inside the
activated venv; the project kernel should point at
`.venv/share/jupyter/kernels/python3`. If the banner persists in an open
notebook, use the Kernel menu to change or restart the kernel.

## Port already in use

If port 8888 is occupied, the server usually picks the next free port and
prints its URL. Always use the printed URL — including the token — rather
than typing `localhost:8888` yourself, which may reach a different server.

## ModuleNotFoundError: langchain

The notebook kernel is not the project venv. Select the `.venv`
interpreter as the notebook kernel, and run `uv sync --group notebooks`
so the kernel registration exists.

## API key not found

Course helpers check `GOOGLE_API_KEY` (alias `GEMINI_API_KEY`) after
loading `.env`. Run `solutions/01_setup.py` to confirm the key is
present; it reports presence only, never the value.
