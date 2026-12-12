"""Smoke tests for Module 0 solutions.

Everything runs offline: fake models for behavior, and a dummy API key
(constructor only, no network) for the Gemini factory test.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent


def load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sol01 = load_module("sol01", "solutions/01_setup.py")
sol02 = load_module("sol02", "solutions/02_chat_models.py")
sol03 = load_module("sol03", "solutions/03_structured_output.py")


def test_setup_environment_shape():
    env = sol01.check_environment()
    major, minor = (int(part) for part in env["python"].split(".")[:2])
    assert (major, minor) >= (3, 12)
    assert env["key_present"] in {"True", "False"}
    assert env["model"]
    for pkg in ("langchain", "langgraph", "pydantic"):
        assert env[pkg] and env[pkg] != "not installed"


def test_answer_question_with_fake():
    fake = FakeListChatModel(responses=["A canned answer."])
    assert sol02.answer_question("Anything?", model=fake) == "A canned answer."


def test_stream_answer_assembles(capsys):
    fake = FakeListChatModel(responses=["Streamed text."])
    result = sol02.stream_answer("Anything?", model=fake)
    assert result == "Streamed text."
    assert "Streamed text." in capsys.readouterr().out


def test_content_to_text_normalizes_blocks():
    to_text = sol02.content_to_text
    assert to_text("plain") == "plain"
    assert to_text([{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]) == "Hello"
    mixed = ["a", {"type": "other", "text": "ignored"}, {"type": "output_text", "text": "b"}]
    assert to_text(mixed) == "ab"

    class Block:
        type = "text"
        text = "obj"

    assert to_text([Block()]) == "obj"
    assert to_text(None) == ""


def test_stream_answer_handles_block_chunks(capsys):
    # Gemini streams chunks whose .content is a list of text blocks.
    class StubModel:
        def stream(self, messages):
            yield SimpleNamespace(content=[{"type": "text", "text": "Hel"}])
            yield SimpleNamespace(content=[{"type": "text", "text": "lo"}])

    result = sol02.stream_answer("Anything?", model=StubModel())
    assert result == "Hello"
    assert "Hello" in capsys.readouterr().out


def test_extract_action_items_with_fake():
    fake = FakeListChatModel(responses=[sol03.FAKE_JSON])
    result = sol03.extract_action_items(sol03.NOTES, model=fake)
    titles = [item.title for item in result.items]
    assert titles == [
        "Ship Module 0 exercises",
        "Review the notebooks",
        "Water the office plants",
    ]
    assert result.items[0].owner == "Ada"
    assert result.items[0].priority == "high"


def test_priority_pattern_is_enforced():
    with pytest.raises(ValidationError):
        sol03.ActionItem(title="Mystery task", priority="urgent")


def test_get_model_builds_gemini_when_key_present(monkeypatch):
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Either env var works: GOOGLE_API_KEY canonical, GEMINI_API_KEY alias.
    for var in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv(var, "dummy-key-constructor-only")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        fresh = load_module(f"sol02_{var}", "solutions/02_chat_models.py")
        model = fresh.get_model()
        assert isinstance(model, ChatGoogleGenerativeAI)
        assert model.model == "gemini-3.8-flash"


def test_get_model_falls_back_to_fake_without_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert isinstance(sol02.get_model(), FakeListChatModel)
