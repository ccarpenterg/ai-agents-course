"""Solution 04 — LCEL runnables (see exercises/04_lcel.py)."""

import os
from itertools import cycle

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel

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
    """LCEL step: AIMessage -> plain text (see content_to_text)."""
    return content_to_text(message.content)


def build_summary_chain(model: BaseChatModel | None = None):
    model = model or get_model()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize user messages in one sentence."),
            ("human", "{text}"),
        ]
    )
    return prompt | model | RunnableLambda(extract_text)


def build_category_chain(model: BaseChatModel | None = None):
    model = model or get_model()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Classify the message as exactly one of: bug, feature, question."),
            ("human", "{text}"),
        ]
    )
    return prompt | model | RunnableLambda(extract_text)


def build_triage_chain(model: BaseChatModel | None = None):
    model = model or get_model()
    return RunnableParallel(
        {"summary": build_summary_chain(model), "category": build_category_chain(model)}
    )


def summarize_text(text: str, model: BaseChatModel | None = None) -> str:
    return build_summary_chain(model).invoke({"text": text})


def triage(text: str, model: BaseChatModel | None = None) -> dict:
    return build_triage_chain(model).invoke({"text": text})


def main() -> None:
    model = get_model()
    print("summary:", summarize_text(SAMPLE, model))
    print("triage:", triage(SAMPLE, model))
    print("batch summaries:")
    for result in build_summary_chain(model).batch(
        [{"text": SAMPLE}, {"text": "Where is the off switch?"}]
    ):
        print("-", result)


if __name__ == "__main__":
    main()
