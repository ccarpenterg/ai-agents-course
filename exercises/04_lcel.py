"""Exercise 04 — LCEL runnables.

Complete the TODO chains:
  1. build_summary_chain: ChatPromptTemplate (system: summarize in one
     sentence; human: {text}) | model | RunnableLambda(extract_text)
  2. build_category_chain: same shape, system asks for exactly one of
     bug / feature / question.
  3. build_triage_chain: RunnableParallel({"summary": ..., "category": ...})

Helpers (model factory, text extraction) are provided. Runs offline with a
fake model when no Google key is set.
"""

import os
from itertools import cycle

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate  # noqa: F401
from langchain_core.runnables import RunnableLambda, RunnableParallel  # noqa: F401

load_dotenv(find_dotenv())

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GENERIC = "This message needs attention because the notebook kernel failed to start."
SAMPLE = (
    "Hi team, since the update the notebook takes two minutes to open and then "
    "says the kernel doesn't exist. This is blocking our training session today."
)


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai")
    return GenericFakeChatModel(messages=cycle([AIMessage(content=GENERIC)]))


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


def build_summary_chain(model: BaseChatModel | None = None):
    """TODO: prompt | model | RunnableLambda(extract_text)."""
    raise NotImplementedError("TODO: implement build_summary_chain()")


def build_category_chain(model: BaseChatModel | None = None):
    """TODO: prompt (system: classify as bug/feature/question) | model | extract."""
    raise NotImplementedError("TODO: implement build_category_chain()")


def build_triage_chain(model: BaseChatModel | None = None):
    """TODO: RunnableParallel({"summary": summary_chain, "category": category_chain})."""
    raise NotImplementedError("TODO: implement build_triage_chain()")


def main() -> None:
    model = get_model()
    print("summary:", build_summary_chain(model).invoke({"text": SAMPLE}))
    print("triage:", build_triage_chain(model).invoke({"text": SAMPLE}))
    print("batch summaries:")
    for result in build_summary_chain(model).batch(
        [{"text": SAMPLE}, {"text": "Where is the off switch?"}]
    ):
        print("-", result)


if __name__ == "__main__":
    main()
