"""Solution 02 — messages, invoke, and streaming (see exercises/02_chat_models.py)."""

import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv(find_dotenv())

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FAKE_RESPONSE = (
    "A state graph is a program whose steps are nodes connected by edges. "
    "Your data flows through the graph as state, and edges decide what runs next."
)
QUESTION = "Explain what a state graph is in two sentences."


def get_model(fake_responses: list[str] | None = None) -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai")
    return FakeListChatModel(responses=fake_responses or [FAKE_RESPONSE])


def content_to_text(content) -> str:
    """Normalize message content to plain text.

    Providers differ: some return a plain string, Gemini returns a list of
    content blocks like {'type': 'text', 'text': '...'}. str(content) on a
    block list would give you Python repr garbage — extract the text parts.
    """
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


def _messages(question: str) -> list:
    return [
        SystemMessage(content="You are a concise tutor. Answer in at most two sentences."),
        HumanMessage(content=question),
    ]


def answer_question(question: str, model: BaseChatModel | None = None) -> str:
    model = model or get_model()
    response = model.invoke(_messages(question))
    return content_to_text(response.content)


def stream_answer(question: str, model: BaseChatModel | None = None) -> str:
    model = model or get_model()
    full = ""
    for chunk in model.stream(_messages(question)):
        text = content_to_text(chunk.content)
        full += text
        print(text, end="", flush=True)
    print()
    return full


def main() -> None:
    model = get_model()
    print("answer_question:")
    print(answer_question(QUESTION, model))
    print("\nstream_answer:")
    print(stream_answer(QUESTION, model))


if __name__ == "__main__":
    main()
