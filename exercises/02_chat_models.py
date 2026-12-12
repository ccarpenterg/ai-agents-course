"""Exercise 02 — messages, invoke, and streaming.

Implement the two TODO functions. With no GOOGLE_API_KEY the helper below
returns LangChain's FakeListChatModel, so this runs offline.

Expected (fake mode): "answer_question" prints the canned reply, then
"stream_answer" prints the same reply streamed, then the assembled text.
Live mode: a real two-sentence answer about state graphs.
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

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


def answer_question(question: str, model: BaseChatModel | None = None) -> str:
    """TODO: build [SystemMessage tutor, HumanMessage(question)], invoke the
    model, and return the reply text as a str."""
    raise NotImplementedError("TODO: implement answer_question()")


def stream_answer(question: str, model: BaseChatModel | None = None) -> str:
    """TODO: stream the same conversation, print each chunk as it arrives,
    accumulate the text, and return the full assembled string."""
    raise NotImplementedError("TODO: implement stream_answer()")


def main() -> None:
    model = get_model()
    print("answer_question:")
    print(answer_question(QUESTION, model))
    print("\nstream_answer:")
    print(stream_answer(QUESTION, model))


if __name__ == "__main__":
    main()
