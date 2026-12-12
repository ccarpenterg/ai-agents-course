"""Solution 01 — environment check (see exercises/01_setup.py)."""

import os
import sys
from importlib.metadata import PackageNotFoundError, version

from dotenv import find_dotenv, load_dotenv


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def check_environment() -> dict[str, str]:
    load_dotenv(find_dotenv())
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "key_present": str(bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))),
        "model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        "langchain": _package_version("langchain"),
        "langgraph": _package_version("langgraph"),
        "pydantic": _package_version("pydantic"),
    }


def main() -> None:
    env = check_environment()
    print(f"Python:        {env['python']} (>=3.12 required)")
    print(f"GOOGLE_API_KEY present: {env['key_present']}")
    print(f"GEMINI_MODEL:  {env['model']}")
    print(f"langchain:     {env['langchain']}")
    print(f"langgraph:     {env['langgraph']}")
    print(f"pydantic:      {env['pydantic']}")
    if env["key_present"] == "True":
        print("Status:        OK (live model mode)")
    else:
        print("Status:        OK (offline fake-model mode is fine for Module 0)")


if __name__ == "__main__":
    main()
