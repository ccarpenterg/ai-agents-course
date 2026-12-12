"""Solution 03 — prompt template + Pydantic structured extraction.

See exercises/03_structured_output.py. The parser path runs with fakes and
live models alike; `extract_action_items_structured` shows the preferred
provider-enforced path and only runs live.
"""

import json
import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

load_dotenv(find_dotenv())

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

NOTES = (
    "Ada: ship Module 0 exercises by Friday (high priority). "
    "Ben to review the notebooks; done before the sync if possible (medium). "
    "Someone should water the office plants (low)."
)

FAKE_JSON = json.dumps(
    {
        "items": [
            {
                "title": "Ship Module 0 exercises",
                "owner": "Ada",
                "priority": "high",
                "due": "Friday",
            },
            {
                "title": "Review the notebooks",
                "owner": "Ben",
                "priority": "medium",
                "due": None,
            },
            {
                "title": "Water the office plants",
                "owner": "unassigned",
                "priority": "low",
                "due": None,
            },
        ]
    }
)


class ActionItem(BaseModel):
    title: str
    owner: str = Field(default="unassigned")
    priority: str = Field(pattern="^(low|medium|high)$")
    due: str | None = None


class ActionItems(BaseModel):
    items: list[ActionItem]


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai", temperature=0)
    return FakeListChatModel(responses=[FAKE_JSON])


def build_extraction_prompt() -> ChatPromptTemplate:
    parser = PydanticOutputParser(pydantic_object=ActionItems)
    return ChatPromptTemplate.from_messages(
        [
            ("system", "Extract action items from meeting notes.\n{format_instructions}"),
            ("human", "Notes:\n{notes}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())


def extract_action_items(notes: str, model: BaseChatModel | None = None) -> ActionItems:
    model = model or get_model()
    parser = PydanticOutputParser(pydantic_object=ActionItems)
    chain = build_extraction_prompt() | model | parser
    return chain.invoke({"notes": notes})


def extract_action_items_structured(notes: str, model: BaseChatModel) -> ActionItems:
    """Provider-enforced path (live models only; fakes don't support it)."""
    structured = model.with_structured_output(ActionItems)
    messages = [
        SystemMessage(content="Extract action items from meeting notes."),
        HumanMessage(content=f"Notes:\n{notes}"),
    ]
    return structured.invoke(messages)


def print_items(result: ActionItems) -> None:
    for item in result.items:
        print(f"- [{item.priority}] {item.title} (owner: {item.owner}, due: {item.due})")


def main() -> None:
    print("Parser path:")
    print_items(extract_action_items(NOTES))

    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        print("\nProvider-enforced path (with_structured_output):")
        print_items(extract_action_items_structured(NOTES, get_model()))
    else:
        print("\n(with_structured_output path shown live only — set GOOGLE_API_KEY to run it)")


if __name__ == "__main__":
    main()
