"""Exercise 03 — prompt template + Pydantic structured extraction.

Complete the TODOs:
  1. Define ActionItem / ActionItems with the fields from the lecture:
     title (required), owner (default "unassigned"),
     priority matching ^(low|medium|high)$, due (optional str),
     and items: list[ActionItem].
  2. build_extraction_prompt(): ChatPromptTemplate with a
     {format_instructions} system variable bound via .partial(...),
     and a human message containing {notes}.
  3. extract_action_items(): chain prompt | model | PydanticOutputParser
     and invoke it with the notes.

Offline, get_model() returns a fake serving canned JSON, so it runs with
no API key. Live, the real model follows the parser's format instructions.
"""

import json
import os

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import BaseModel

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
    # TODO: title: str; owner default "unassigned";
    # priority with pattern ^(low|medium|high)$; due: str | None = None
    ...


class ActionItems(BaseModel):
    # TODO: items: list[ActionItem]
    ...


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai", temperature=0)
    return FakeListChatModel(responses=[FAKE_JSON])


def build_extraction_prompt():
    """TODO: ChatPromptTemplate.from_messages([...]).partial(
    format_instructions=parser.get_format_instructions())"""
    raise NotImplementedError("TODO: implement build_extraction_prompt()")


def extract_action_items(notes: str, model: BaseChatModel | None = None) -> ActionItems:
    """TODO: prompt | model | PydanticOutputParser, then invoke({"notes": notes})."""
    raise NotImplementedError("TODO: implement extract_action_items()")


def main() -> None:
    result = extract_action_items(NOTES)
    for item in result.items:
        print(f"- [{item.priority}] {item.title} (owner: {item.owner}, due: {item.due})")


if __name__ == "__main__":
    main()
