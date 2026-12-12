"""Solution 08 — built-in LangChain agent (see exercises/08_built_in_agent.py)."""

import os
from typing import Any

from dotenv import find_dotenv, load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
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


class ScriptedModel(GenericFakeChatModel):
    """Fake model returning a scripted tool call, then a final answer.

    create_agent binds tools internally; GenericFakeChatModel.bind_tools is
    unimplemented, so stub it to return self (see Lesson 05).
    """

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


def build_agent(model: BaseChatModel | None = None) -> Any:
    return create_agent(
        model=model or get_model(),
        tools=TOOLS,
        system_prompt="You are a concise assistant. Use tools for counting and arithmetic.",
    )


def ask_agent(question: str, agent: Any = None) -> str:
    agent = agent or build_agent()
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    return content_to_text(result["messages"][-1].content)


def main() -> None:
    print(ask_agent(QUESTION))


if __name__ == "__main__":
    main()
