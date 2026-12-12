"""Exercise 01 — environment check.

Complete `check_environment()` so the script verifies the course setup
without ever printing secret values.

Expected output shape (values vary):

    Python:        3.13.x (>=3.12 required)
    GOOGLE_API_KEY present: True/False
    GEMINI_MODEL:  gemini-3.8-flash
    langchain:     1.x
    langgraph:     1.x
    pydantic:      2.x
    Status:        OK (offline fake-model mode is fine for Module 0)
"""

import sys  # noqa: F401  (your check_environment implementation needs this)
from importlib.metadata import PackageNotFoundError, version


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def check_environment() -> dict[str, str]:
    """Return setup facts as strings. TODO: fill in each value.

    Keys: "python", "key_present", "model", "langchain", "langgraph", "pydantic".
    Hints:
      - python: f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
      - key_present: include env loading (python-dotenv), check GOOGLE_API_KEY
        or its GEMINI_API_KEY alias, and report bool only — NEVER the key value.
      - model: GEMINI_MODEL env var, default "gemini-3.8-flash".
      - package versions: use the _package_version helper above.
    """
    raise NotImplementedError("TODO: implement check_environment()")


def main() -> None:
    env = check_environment()
    print(f"Python:        {env['python']} (>=3.12 required)")
    print(f"GOOGLE_API_KEY present: {env['key_present']}")
    print(f"GEMINI_MODEL:  {env['model']}")
    print(f"langchain:     {env['langchain']}")
    print(f"langgraph:     {env['langgraph']}")
    print(f"pydantic:      {env['pydantic']}")
    print("Status:        OK (offline fake-model mode is fine for Module 0)")


if __name__ == "__main__":
    main()
