# 09 — Context & memory strategies

**Goals**

- Keep conversations inside a token budget with `trim_messages`.
- Compress old turns with a summarizer chain instead of dropping them.
- Combine both: summary + trimmed recent tail + new question.

**Prerequisites:** Lessons 02–04 (messages, chains). Live summarization is one small Gemini call; everything else runs offline.

> Companion notebook: [`notebooks/09-context-memory.ipynb`](../notebooks/09-context-memory.ipynb) ·
> Exercise: [`exercises/09_context_memory.py`](../exercises/09_context_memory.py) ·
> Solution: [`solutions/09_context_memory.py`](../solutions/09_context_memory.py)

## The problem: history is unbounded, context windows aren't

Lesson 02's rule — *the model remembers only what you send* — collides with
cost and context limits on long conversations. Two tools:

### Trimming: keep the tail

```python
from langchain_core.messages import trim_messages
from langchain_core.messages.utils import count_tokens_approximately

trimmed = trim_messages(
    history,
    strategy="last",                 # keep the most recent messages
    max_tokens=100,
    token_counter=count_tokens_approximately,
    include_system=True,             # never trim the system prompt
    start_on="human",                # don't start mid-exchange
    allow_partial=False,             # drop whole messages only
)
```

`count_tokens_approximately` is a heuristic counter (character/word based)
— good enough for budgeting, not billing. `start_on="human"` matters:
starting on an AI reply whose question you trimmed makes answers float
free of their questions.

### Summarizing: compress the head

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarize the conversation so far in at most two sentences."),
    ("human", "{conversation}"),
])
summary = (prompt | model | RunnableLambda(extract_text)).invoke(
    {"conversation": format_history(history)})
```

The summarizer is an ordinary chain (Lesson 04) — Lesson 03's parser
discipline not needed here, just text out via `extract_text`.

## The combined pattern

```python
if count_tokens_approximately(history) <= max_tokens:
    return [*history, HumanMessage(content=question)]
summary = summarize_history(history, model)
recent = trim_history(history, max_tokens=max_tokens // 2)
return [
    SystemMessage(content=f"Summary of earlier conversation: {summary}"),
    *recent,
    HumanMessage(content=question),
]
```

Short conversations pass through untouched (no summarizer call, no
information loss). Long ones become *summary + recent tail*, so old facts
survive in compressed form and recent turns stay verbatim. Note the demo
history's original system message also survives inside the trimmed tail —
two system messages is fine for these providers, but production code
often drops the original once a summary system message exists.

## Trimming vs summarizing (and what's next)

| | Trimming | Summarizing |
|---|---|---|
| Cost | Free, instant | One model call |
| Fidelity | Verbatim recent turns | Lossy compression of older turns |
| Failure mode | Old facts vanish | Summary omits or distorts details |

This is *short-term* context management inside one conversation.
Long-term, cross-conversation memory (user profiles, stored facts) is a
different mechanism — LangGraph's `Store`, in Module 3.

## Checkpoint questions

1. Why does trimming use `start_on="human"`?
2. When is summarizing worth its model call?
3. In the combined pattern, what happens to messages that are neither in the summary's source range nor the trimmed tail — what risk does that create?

## Next

Module 2 — LangGraph core: state, graphs, checkpointing, interrupts.
