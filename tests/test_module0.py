"""Smoke tests for Module 0 solutions (offline, fake models only)."""

import importlib.util
from pathlib import Path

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
