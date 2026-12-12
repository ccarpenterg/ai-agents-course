# CrewAI notes

## Core abstractions

CrewAI organizes multi-agent work around three objects. An **Agent** is a
role with a goal, backstory, tools, and an LLM. A **Task** is a unit of
work with a description, an expected output, and optional context from
earlier tasks. A **Crew** runs a set of agents and tasks using a process:
sequential (tasks in order) or hierarchical (a manager agent delegates).

## When CrewAI fits

CrewAI is fast for prototyping role-based workflows — researcher, writer,
reviewer — where the flow is mostly "do these tasks in order" or "let a
manager delegate." Custom tools are plain functions wrapped as CrewAI
tools, and the same function can usually be adapted for LangChain or
LangGraph with a thin wrapper.

## Trade-offs vs LangGraph

CrewAI hides control flow inside the process abstraction, which is
convenient but makes durable state, restarting mid-run, and fine-grained
human interrupts harder to reason about. LangGraph makes state and edges
explicit, at the cost of more code. Choose CrewAI for quick role-based
crews; choose LangGraph when you need explicit control, persistence, or
replay.
