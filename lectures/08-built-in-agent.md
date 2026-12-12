# 08 — Built-in agent

**Goals**

- Build a working tool-using agent in three lines with `create_agent`.
- Compare it honestly against your Lesson 05 manual loop.
- Know the triggers for moving to LangGraph (next module).

**Prerequisites:** Lesson 05 (manual tool loop). Offline demos use the scripted-model pattern from that lesson.

> Companion notebook: [`notebooks/08-built-in-agent.ipynb`](../notebooks/08-built-in-agent.ipynb) ·
> Exercise: [`exercises/08_built_in_agent.py`](../exercises/08_built_in_agent.py) ·
> Solution: [`solutions/08_built_in_agent.py`](../solutions/08_built_in_agent.py)

## The three-line agent

```python
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=[word_count, add_numbers],
    system_prompt="You are a concise assistant. Use tools for counting and arithmetic.",
)
result = agent.invoke({"messages": [HumanMessage(content=question)]})
final_text = content_to_text(result["messages"][-1].content)
```

`create_agent` (LangChain 1.x) returns a compiled LangGraph graph
underneath — state is `{"messages": [...]}`, and the loop you wrote in
Lesson 05 (model → tool calls → ToolMessages → model) runs inside it. The
result's `messages` list is the full transcript; the last message is the
answer, which is why `ask_agent` extracts from `messages[-1]` (with
`content_to_text`, per Lesson 02's Gemini block-list lesson).

Offline, the scripted fake works unchanged: `ScriptedModel` stubs
`bind_tools` to return itself, so `create_agent` drives the canned
tool-call → ToolMessage → final-answer sequence. Live, Gemini emits real
tool calls (verified in the notebook).

## Manual loop vs built-in agent

| | Manual loop (Lesson 05) | `create_agent` |
|---|---|---|
| Loop logic | Yours — visible, testable | Built in, hidden |
| State | A list you pass around | Graph state (`messages` + extensions) |
| Custom routing/retries | Write it yourself | Middleware/hooks, or drop to LangGraph |
| Good for | Learning, exotic control flow | Standard tool agents, fast |

Neither is "the real one." The manual loop is how you learn what an agent
*is*; `create_agent` is what you reach for when the standard loop is all
you need.

## When to drop to LangGraph directly

You need explicit state schemas beyond messages, branching logic the
built-in loop can't express, durable checkpointing with human interrupts,
or subgraphs — that's Module 2, starting next. A useful heuristic: if you
find yourself fighting the built-in agent's defaults, you wanted a graph.

## Checkpoint questions

1. What does `create_agent` return, and what shape is its input/output?
2. Why does `ask_agent` read `messages[-1]` instead of a single response field?
3. Name one requirement that should push you from `create_agent` to LangGraph.

## Next

[09 — Context & memory strategies](09-context-memory.md)
