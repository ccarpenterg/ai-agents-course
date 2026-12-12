"""Exercise 09 — context/memory strategies.

Complete the TODOs:
  1. trim_history: trim_messages(strategy="last", max_tokens=...,
       token_counter=count_tokens_approximately, include_system=True,
       start_on="human", allow_partial=False)
  2. summarize_history: empty -> ""; else prompt | model | RunnableLambda(extract_text)
       with format_history(messages) as {conversation}.
  3. prepare_messages: if count_tokens_approximately(history) <= max_tokens,
       return history + [HumanMessage(question)]; else return
       [SystemMessage(f"Summary of earlier conversation: {summary}"),
        *trim_history(history, max_tokens // 2), HumanMessage(question)].

Model factory, text helpers, format_history, and the demo history are provided.
"""

import os
from itertools import cycle

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,  # noqa: F401
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.prompts import ChatPromptTemplate  # noqa: F401
from langchain_core.runnables import RunnableLambda  # noqa: F401

load_dotenv(find_dotenv())

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
TOPICS = [
    "the Jupyter kernel error on port 8888",
    "whether CrewAI or LangGraph fits a research workflow",
    "how checkpointing resumes a paused graph",
    "what temperature does on the default Gemini model",
    "when to trim versus summarize a long conversation",
    "how the RAG chain cites its sources",
    "why the notebook server must come from the project venv",
    "how subgraphs compose larger graphs",
]


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai")
    return GenericFakeChatModel(
        messages=cycle(
            [AIMessage(content="Summary: we discussed kernels, ports, and graph patterns.")]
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


def extract_text(message) -> str:
    """Provided LCEL step: AIMessage -> plain text."""
    return content_to_text(message.content)


def format_history(messages: list) -> str:
    """Provided: render messages as 'Role: text' lines for the summarizer."""
    lines = []
    for msg in messages:
        role = type(msg).__name__.removesuffix("Message")
        lines.append(f"{role}: {content_to_text(msg.content)}")
    return "\n".join(lines)


def trim_history(messages: list, max_tokens: int = 100) -> list:
    """TODO: trim_messages keeping the most recent max_tokens (system included)."""
    raise NotImplementedError("TODO: implement trim_history()")


def summarize_history(messages: list, model: BaseChatModel | None = None) -> str:
    """TODO: chain prompt | model | extract over format_history(messages)."""
    raise NotImplementedError("TODO: implement summarize_history()")


def prepare_messages(
    question: str,
    history: list,
    model: BaseChatModel | None = None,
    max_tokens: int = 200,
) -> list:
    """TODO: short history passes through; long history gets summary + trimmed tail."""
    raise NotImplementedError("TODO: implement prepare_messages()")


def build_demo_history() -> list:
    messages = [SystemMessage(content="You are a helpful tutor.")]
    for i, topic in enumerate(TOPICS):
        messages.append(HumanMessage(content=f"Question {i + 1}: can you explain {topic}?"))
        messages.append(AIMessage(content=f"Answer {i + 1}: a short explanation of {topic}."))
    return messages


def main() -> None:
    history = build_demo_history()
    print(f"history: {len(history)} messages, ~{count_tokens_approximately(history)} tokens")
    trimmed = trim_history(history, max_tokens=100)
    print(f"trimmed to 100 tokens: {len(trimmed)} messages")

    prepared = prepare_messages(
        "So which came first, the port problem or the kernel problem?", history
    )
    print(f"prepared: {len(prepared)} messages")
    for msg in prepared:
        print(f"- {type(msg).__name__}: {content_to_text(msg.content)[:80]}")

    model = get_model()
    answer = model.invoke(prepared)
    print("\nanswer:", content_to_text(answer.content)[:200])


if __name__ == "__main__":
    main()
