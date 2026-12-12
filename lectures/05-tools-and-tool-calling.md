# 05 — Tools & the manual tool-calling loop

**Goals**

- Turn a Python function into a tool with `@tool` (name, docstring, and type hints become the schema the model sees).
- Read `AIMessage.tool_calls` and answer with `ToolMessage`s.
- Implement the model↔tools loop by hand — the loop every agent framework automates.

**Prerequisites:** Lessons 02–04 (messages, `content_to_text`, chains).

> Companion notebook: [`notebooks/05-tools.ipynb`](../notebooks/05-tools.ipynb) ·
> Exercise: [`exercises/05_tools.py`](../exercises/05_tools.py) ·
> Solution: [`solutions/05_tools.py`](../solutions/05_tools.py)

## Tools are functions with a schema

```python
from langchain_core.tools import tool

@tool
def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())
```

The decorator derives the tool's **name** (`word_count`), **description**
(docstring — this is what the model reads to decide when to call it), and
**argument schema** (from type hints). Write docstrings for the model, not
for future maintainers: "Count the words in a text being analyzed for
length" beats "helper."

## Binding tools to a model

```python
bound = model.bind_tools([word_count, add_numbers])
ai = bound.invoke(messages)
```

Binding advertises the tools to the provider. The model may then reply
with `tool_calls` instead of (or alongside) text:

```python
ai.tool_calls
# [{"name": "word_count", "args": {"text": "..."}, "id": "call_1", "type": "tool_call"}]
```

With Gemini, such a message's `.content` is typically empty or block-list
text — `tool_calls` is where the request lives. This is verified live in
the notebook (and is exactly why Lesson 02's normalization matters only
for final text answers).

## The manual loop

```python
messages = [SystemMessage(...), HumanMessage(content=question)]
for _ in range(max_steps):
    ai = bound.invoke(messages)
    if not ai.tool_calls:
        return content_to_text(ai.content)     # final answer
    messages.append(ai)
    for call in ai.tool_calls:
        result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
        messages.append(ToolMessage(
            content=str(result), tool_call_id=call["id"], name=call["name"]))
```

Rules that make this work:

- **Append the AI message before its ToolMessages.** The conversation must
  show request-then-result pairing, and each `ToolMessage.tool_call_id`
  must match the call it answers.
- **Cap the loop** (`max_steps`). A model that keeps requesting tools
  forever is a billing incident, not a hang.
- **Tool errors come back as ToolMessages**, not exceptions: catch inside
  the loop, put `str(error)` in the ToolMessage content, and let the model
  recover or tell the user. An unhandled exception kills the turn.
- **You own dispatch.** `TOOLS_BY_NAME` is your allowlist — the model can
  only call what you bound, but validate arguments again inside tools that
  touch the outside world (files, networks, money).

## Testing the loop offline

`GenericFakeChatModel.bind_tools` is unimplemented, so the course uses a
scripted subclass whose `bind_tools` returns itself and whose iterator
plays *[tool-call message, final answer]*:

```python
class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self
```

That doubles as your pattern for deterministic agent tests in Module 5:
script the model's turns, assert on the loop's behavior, spend nothing.

## Checkpoint questions

1. What three things does `@tool` derive from your function definition?
2. Why must the AI message be appended before its ToolMessages?
3. What happens (in billing terms) if you omit `max_steps`?

## Next

[06 — Embeddings & vector stores](06-embeddings-vector-stores.md)
