"""Exercise 05 — manual tool-calling loop.

Implement run_tool_agent():
  1. Bind TOOLS to the model: bound = model.bind_tools(TOOLS)
  2. Start with [SystemMessage, HumanMessage(question)].
  3. Loop up to max_steps: ai = bound.invoke(messages); if ai.tool_calls is
     empty, return {"answer": content_to_text(ai.content), ...}.
  4. Otherwise append ai, run each tool by name, append a ToolMessage with
     str(result) and tool_call_id=call["id"], and log the call.

Tools, the scripted fake model (offline demo), and text helpers are provided.
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: F401
from langchain_core.tools import tool

load_dotenv(find_dotenv())

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
DEMO_TEXT = "LangGraph graphs state flows between nodes"
QUESTION = f"How many words are in '{DEMO_TEXT}'? Use the word_count tool."


@tool
def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


TOOLS = [word_count, add_numbers]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


class ScriptedModel(GenericFakeChatModel):
    """Provided fake: scripted tool call, then a final answer."""

    def bind_tools(self, tools, **kwargs):
        return self


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai")
    return ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "word_count",
                            "args": {"text": DEMO_TEXT},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content=f"That text has {len(DEMO_TEXT.split())} words."),
            ]
        )
    )


def content_to_text(content) -> str:
    """Provided helper: normalize str-or-block-list content to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", "output_text"):
                parts.append(block.get("text", ""))
            elif getattr(block, "type", None) in ("text", "output_text"):
                parts.append(getattr(block, "text", ""))
        return "".join(parts)
    return ""


def run_tool_agent(question: str, model: BaseChatModel | None = None, max_steps: int = 5) -> dict:
    """TODO: the manual model<->tools loop described in the module docstring.

    Return {"answer": str, "tool_calls": [{"name", "args", "result"}], "messages": [...]}.
    """
    raise NotImplementedError("TODO: implement run_tool_agent()")


def main() -> None:
    result = run_tool_agent(QUESTION)
    print("tool calls:", result["tool_calls"])
    print("answer:", result["answer"])


if __name__ == "__main__":
    main()
