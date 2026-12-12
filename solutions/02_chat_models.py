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
        return init_chat_model(MODEL_NAME, model_provider="google_genai", temperature=0)
    return FakeListChatModel(responses=fake_responses or [FAKE_RESPONSE])


def _messages(question: str) -> list:
    return [
        SystemMessage(content="You are a concise tutor. Answer in at most two sentences."),
        HumanMessage(content=question),
    ]


def answer_question(question: str, model: BaseChatModel | None = None) -> str:
    model = model or get_model()
    response = model.invoke(_messages(question))
    return response.content if isinstance(response.content, str) else str(response.content)


def stream_answer(question: str, model: BaseChatModel | None = None) -> str:
    model = model or get_model()
    full = ""
    for chunk in model.stream(_messages(question)):
        text = chunk.content if isinstance(chunk.content, str) else ""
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
