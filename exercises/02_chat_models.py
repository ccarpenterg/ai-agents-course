"""Exercise 02 — messages, invoke, and streaming.

Implement the two TODO functions. With no Google API key the helper below
returns LangChain's FakeListChatModel, so this runs offline.

Expected (fake mode): "answer_question" prints the canned reply, then
"stream_answer" prints the same reply streamed, then the assembled text.
Live mode: a real two-sentence answer about state graphs.

Note: message `.content` is NOT always a string. Some providers (Gemini
included) return a list of content blocks. The provided `content_to_text`
helper normalizes both shapes — use it for response and chunk content.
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
        return init_chat_model(MODEL_NAME, model_provider="google_genai")
    return FakeListChatModel(responses=fake_responses or [FAKE_RESPONSE])


def content_to_text(content) -> str:
    """Provided helper: normalize message content (str or block list) to text."""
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


def answer_question(question: str, model: BaseChatModel | None = None) -> str:
    """TODO: build [SystemMessage tutor, HumanMessage(question)], invoke the
    model, and return content_to_text(response.content)."""
    raise NotImplementedError("TODO: implement answer_question()")


def stream_answer(question: str, model: BaseChatModel | None = None) -> str:
    """TODO: stream the same conversation, print content_to_text(chunk.content)
    as it arrives, accumulate the text, and return the full assembled string."""
    raise NotImplementedError("TODO: implement stream_answer()")


def main() -> None:
    model = get_model()
    print("answer_question:")
    print(answer_question(QUESTION, model))
    print("\nstream_answer:")
    print(stream_answer(QUESTION, model))


if __name__ == "__main__":
    main()
