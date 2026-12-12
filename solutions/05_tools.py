"""Solution 05 — manual tool-calling loop (see exercises/05_tools.py)."""

import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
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
    """Fake chat model that returns a scripted tool call, then a final answer.

    GenericFakeChatModel.bind_tools is unimplemented, so stub it to return
    self: the script (not the bound tools) drives the demo.
    """

    def bind_tools(self, tools, **kwargs):
        return self


def _scripted_messages() -> list[AIMessage]:
    return [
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


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai")
    return ScriptedModel(messages=iter(_scripted_messages()))


def content_to_text(content) -> str:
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
    """Manual loop: model -> tool calls -> ToolMessage -> model ... until final answer."""
    model = model or get_model()
    bound = model.bind_tools(TOOLS)
    messages = [
        SystemMessage(
            content="You are a helpful assistant. Use tools when arithmetic or counting is needed."
        ),
        HumanMessage(content=question),
    ]
    tool_log = []
    for _ in range(max_steps):
        ai = bound.invoke(messages)
        if not ai.tool_calls:
            return {
                "answer": content_to_text(ai.content),
                "tool_calls": tool_log,
                "messages": messages,
            }
        messages.append(ai)
        for call in ai.tool_calls:
            tool_obj = TOOLS_BY_NAME[call["name"]]
            result = tool_obj.invoke(call["args"])
            messages.append(
                ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
            )
            tool_log.append({"name": call["name"], "args": call["args"], "result": result})
    return {
        "answer": content_to_text(messages[-1].content),
        "tool_calls": tool_log,
        "messages": messages,
    }


def main() -> None:
    result = run_tool_agent(QUESTION)
    print("tool calls:", result["tool_calls"])
    print("answer:", result["answer"])


if __name__ == "__main__":
    main()
