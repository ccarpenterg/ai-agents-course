# 03 — Prompts & structured output

**Goals**

- Build prompts with `ChatPromptTemplate` instead of f-string soup.
- Define a Pydantic schema and extract validated objects from free-form notes.
- Know the two structured-output paths (`with_structured_output` vs. output parser) and when each applies.

**Prerequisites:** Lesson 02 (messages, models).

> Companion notebook: [`notebooks/03-prompts-and-structured-output.ipynb`](../notebooks/03-prompts-and-structured-output.ipynb) ·
> Exercise: [`exercises/03_structured_output.py`](../exercises/03_structured_output.py) ·
> Solution: [`solutions/03_structured_output.py`](../solutions/03_structured_output.py)

## Prompts as templates, not strings

Hand-built message lists stop scaling the moment a prompt has variables —
so LangChain templates them:

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a project assistant. Extract action items from meeting notes."),
    ("human", "Notes:\n{notes}"),
])

rendered = prompt.invoke({"notes": "Ada: ship Module 0 by Friday (high priority)."})
for msg in rendered.to_messages():
    print(type(msg).__name__, repr(msg.content))
```

`from_messages` takes `(role, template)` pairs; `{notes}` is a variable
filled at invoke time. Rendering first and printing the messages is a
genuine debugging skill — most "the model did something weird" bugs are
visible in the rendered prompt.

## The schema is the contract

Structured output means: *you* define the shape, the framework enforces it,
and your code receives a typed object instead of prose to scrape:

```python
from pydantic import BaseModel, Field

class ActionItem(BaseModel):
    title: str
    owner: str = Field(default="unassigned")
    priority: str = Field(pattern="^(low|medium|high)$")
    due: str | None = None

class ActionItems(BaseModel):
    items: list[ActionItem]
```

Note the design choices, because they are the lesson:

- `owner` has a **default** — real notes often omit it, and the schema says so.
- `priority` is **pattern-constrained** — validation failures become loud
  errors at your boundary instead of silent junk downstream.
- `due` is free text on purpose. Dates in notes are messy ("by Friday");
  forcing ISO dates into this schema would make extraction fail constantly.

## Path A — `with_structured_output` (preferred with live providers)

```python
structured_model = model.with_structured_output(ActionItems)
result: ActionItems = structured_model.invoke(messages)   # typed object out
```

Provider-enforced: the schema is handed to the API (as a tool/response
format), so the model *cannot* return prose that needs scraping. This is the
path you use in production with real providers — and the path the tools and
agents in later modules build on.

Caveat for learning: LangChain's fake models don't implement
`with_structured_output`, so key-free runs can't use it. The notebook shows
this path guarded by a key check; the executed path is B below, which works
with fakes **and** live models.

## Path B — prompt + `PydanticOutputParser`

The classic composable approach: the prompt asks for JSON matching the
schema, and a parser validates it into your Pydantic object:

```python
from langchain_core.output_parsers import PydanticOutputParser

parser = PydanticOutputParser(pydantic_object=ActionItems)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract action items.\n{format_instructions}"),
    ("human", "Notes:\n{notes}"),
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | model | parser
result: ActionItems = chain.invoke({"notes": notes})
```

- `get_format_instructions()` renders your schema as explicit JSON
  instructions; `.partial(...)` binds them once instead of passing them at
  every call.
- `prompt | model | parser` is your first real chain (LCEL, next module):
  each step's output feeds the next, and the parser is what turns text into
  a validated object — or raises, loudly, if the model disobeyed.
- With a fake model, `FakeListChatModel(responses=['{"items": [...]}'])`
  makes this path run offline and deterministically.

## Which path when?

| | `with_structured_output` | `PydanticOutputParser` |
|---|---|---|
| Enforcement | Provider-side (schema/tool call) | App-side (parse + validate) |
| Needs a capable live provider | Yes | Works with any text model, incl. fakes |
| Failure mode | Provider rejects/returns no tool call | Parse/validation error you can catch and retry |
| Course use | Live-path teaching, later agent modules | Executed demos, offline tests, retry loops |

## Pitfalls

- **Validating prose with regex.** If you have a schema, parse against it.
- **Over-constraining v1 schemas.** Every required field is a failure mode;
  defaults and `None` are design tools, not weaknesses.
- **Printing the prompt too late.** Render and inspect messages before the
  first API call whenever output looks wrong.

## Checkpoint questions

1. Why does `owner` deserve a default but `title` must stay required?
2. What does `.partial(format_instructions=...)` buy you over passing it per invoke?
3. A live provider returns text that fails Pydantic validation via Path B. What are your two structural options?

## Next

Module 1 — LangChain core: LCEL runnables, tools, embeddings/RAG.
