# 02 — Chat models, messages & streaming

**Goals**

- Build a chat model with `init_chat_model` and read its configuration from the environment.
- Understand the message list (`system` / `human` / `ai`) as the actual state you send to a provider.
- Use `invoke`, `stream`, and `astream`, and know when each is appropriate.

**Prerequisites:** Lesson 01 (environment + `.env`).

> Companion notebook: [`notebooks/02-chat-models.ipynb`](../notebooks/02-chat-models.ipynb) ·
> Exercise: [`exercises/02_chat_models.py`](../exercises/02_chat_models.py) ·
> Solution: [`solutions/02_chat_models.py`](../solutions/02_chat_models.py)

## A model is a runnable you call with messages

Everything in this course sends a **list of messages** to a chat model and
gets a message back:

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

messages = [
    SystemMessage(content="You are a concise tutor."),
    HumanMessage(content="Explain what a state graph is in two sentences."),
]
response: AIMessage = model.invoke(messages)
print(response.content)
```

Three message types cover most of the course:

| Type | Who wrote it | Typical use |
|---|---|---|
| `SystemMessage` | you (the developer) | Persona, constraints, output rules — set once per conversation |
| `HumanMessage` | the user | The actual request |
| `AIMessage` | the model | Its reply; also what you append back into history for multi-turn |

Later lessons add `ToolMessage` (result of a tool call) — at that point,
building the message list *is* building the agent's memory.

> **String shorthand:** `model.invoke("Explain X")` works — LangChain wraps
> the string in a `HumanMessage`. Handy in quick demos, but real code should
> build explicit messages: you need the system prompt and the history anyway.

## Creating the model: `init_chat_model`

```python
import os
from langchain.chat_models import init_chat_model

model = init_chat_model(
    os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    model_provider="google_genai",
    temperature=0,
)
```

- **Provider-agnostic constructor.** `init_chat_model` returns the concrete
  provider class (`ChatGoogleGenerativeAI` here). Changing provider later is a
  constructor-argument change, not a rewrite — the course defaults to Gemini
  (`model_provider="google_genai"`).
- **Configuration via env.** Model name and key never appear as literals in
  code (Lesson 01), which is what makes the same exercise runnable for every
  learner.
- **`temperature=0`** for teaching/extraction: minimal sampling variance.
  Raise it deliberately when you *want* variety (brainstorming, generation).

## The offline fallback you'll see everywhere

With no `GOOGLE_API_KEY` (or its `GEMINI_API_KEY` alias — Google's libraries
accept either), course code swaps in a fake:

```python
from langchain_core.language_models.fake_chat_models import FakeListChatModel

def get_model(fake_responses=None):
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai", temperature=0)
    return FakeListChatModel(responses=fake_responses or ["(fake response)"])
```

It's the same interface — `invoke`, `stream`, `astream` all work — with
canned text. Use it whenever you're testing *your* logic (message assembly,
streaming handling) rather than the model's behavior. Note the fake streams
character-by-character; a live model streams token chunks. Your accumulation
code must not care.

## Streaming: render as it arrives

```python
full = ""
for chunk in model.stream(messages):
    text = chunk.content if isinstance(chunk.content, str) else ""
    full += text
    print(text, end="", flush=True)
```

- `stream(...)` yields `AIMessageChunk`s; concatenate `.content` to rebuild
  the full reply (keep the accumulated text — you'll often need it whole).
- Some providers emit non-string content parts (e.g. structured blocks);
  the `isinstance` guard keeps accumulation robust.
- `astream(...)` is the async twin (`async for chunk in model.astream(...)`).
  Module 2 uses streaming modes properly; here just know both exist and are
  drop-in at call sites.

## Reading a response like an engineer

Beyond `.content`, an `AIMessage` carries metadata worth checking while
learning:

- `response.response_metadata` — provider details such as the finish reason.
- `response.usage_metadata` — input/output token counts when the provider
  reports them (your cost smoke alarm; fakes report nothing).
- `response.tool_calls` — empty until Lesson 04 (tools); then it's the most
  important field on the message.

## Pitfalls

- **Expecting the model to remember.** It doesn't. Statelessness is total:
  no messages in the list, no memory. Multi-turn = you resend history.
- **One giant system prompt.** System messages set *constraints and persona*;
  per-request instructions belong in the human message (or a template —
  next lesson).
- **Debugging with temperature 1.** You'll chase variance that isn't a bug.
  Pin 0 while learning behavior; loosen later on purpose.

## Checkpoint questions

1. What exactly do you lose by using the `model.invoke("...")` string shorthand in real code?
2. Why must streaming accumulation tolerate both token chunks (live) and character chunks (fake)?
3. Where does conversation "memory" physically live between two calls?

## Next

[03 — Prompts & structured output](03-prompts-and-structured-output.md)
