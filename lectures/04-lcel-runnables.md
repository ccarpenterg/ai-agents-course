# 04 — LCEL runnables: sequences, parallel branches, batch

**Goals**

- Read any `prompt | model | parser` chain as a composition of **runnables**.
- Branch with `RunnableParallel` and fan out with `.batch()`.
- Avoid the message-vs-content extraction bug that silently empties chain output.

**Prerequisites:** Lessons 01–03 (models, messages, `content_to_text`).

> Companion notebook: [`notebooks/04-lcel.ipynb`](../notebooks/04-lcel.ipynb) ·
> Exercise: [`exercises/04_lcel.py`](../exercises/04_lcel.py) ·
> Solution: [`solutions/04_lcel.py`](../solutions/04_lcel.py)

## The Runnable protocol

A runnable is anything with `invoke` (and usually `batch`, `stream`,
`ainvoke`, `astream`): prompts, chat models, parsers, plain functions
wrapped in `RunnableLambda`, dicts of runnables. Lesson 03's chain worked
because each step's output became the next step's input:

```python
chain = prompt | model | RunnableLambda(extract_text)
result = chain.invoke({"notes": "..."})
```

Two composition operators cover most of LCEL:

| Operator | Meaning |
|---|---|
| `a \| b \| c` | Sequence: pipe output of `a` into `b`, then `c` |
| `RunnableParallel({...})` | Fan-out: run every branch on the *same* input, collect a dict |

## Parallel branches: one input, several answers

Triage is the canonical example — summarize *and* classify the same message:

```python
from langchain_core.runnables import RunnableParallel

triage = RunnableParallel(
    {"summary": summary_chain, "category": category_chain}
)
triage.invoke({"text": message})
# {"summary": "...", "category": "bug"}
```

Each branch is itself a chain. Branches may run concurrently, so a fake
model with an ordered response list can assign answers to branches
unpredictably — in tests, prefer a cycling fake that returns the same text
from every branch (or assert on keys/types, not ordering).

## Batch: the same chain, many inputs

```python
chain.batch([{"text": msg1}, {"text": msg2}])
```

`batch` applies the runnable to each input (concurrently where the
provider allows) and returns results in input order. Use it for bulk
classification, embedding-adjacent preprocessing, and tests over datasets.

## The extraction bug (now you know to look for it)

In a chain, the step after a chat model receives the whole `AIMessage`,
**not** its `.content`:

```python
# WRONG: content_to_text(message) -> "" (an AIMessage is neither str nor list)
chain = prompt | model | RunnableLambda(content_to_text)

# RIGHT: unwrap first, then normalize (handles Gemini's block lists)
def extract_text(message) -> str:
    return content_to_text(message.content)

chain = prompt | model | RunnableLambda(extract_text)
```

This bug is silent — no exception, just empty strings — which is why every
solution in this course routes chain output through `extract_text` and why
tests assert non-empty text, not just exit codes.

## Where LCEL stops

Chains are pipelines: data flows forward. The moment you need a *loop*
(model calls a tool, sees the result, decides again), conditional routing,
or resumable state, a pipeline is the wrong shape. That's Module 2
(LangGraph). Lesson 05 builds that loop by hand first — so you can see
exactly what LangGraph will automate.

## Pitfalls

- **Parallel and batch multiply requests.** A triage dict with two branches
  is two model calls per message; `.batch()` over N inputs is N calls. On
  free tiers this matters immediately: `gemini-3.8-flash` allowed only
  **20 generate-content requests per day** on the free tier when this
  lesson was verified live (429 `RESOURCE_EXHAUSTED`, retry in ~12h). One
  run of this lesson's full demo can eat a noticeable share of a free
  quota — which is why every solution also runs fully offline with fakes,
  and why you should count calls before batching anything.

## Checkpoint questions

1. In `prompt | model | parser`, what type does each step receive and return?
2. Why can a scripted fake model make parallel-branch tests flaky?
3. What goes wrong if a chain ends with `RunnableLambda(content_to_text)` instead of `extract_text`?

## Next

[05 — Tools & the manual tool-calling loop](05-tools-and-tool-calling.md)
