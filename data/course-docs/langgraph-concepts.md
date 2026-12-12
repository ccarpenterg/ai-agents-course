# LangGraph concepts

## State

A LangGraph application passes a single state object between nodes. State
is usually a `TypedDict` or Pydantic model whose fields nodes read and
return updates for. Reducers control how updates merge — for example,
appending to a messages list instead of overwriting it.

## Nodes and edges

Nodes are functions (or tools) that transform state. Edges connect nodes.
Conditional edges inspect state to choose the next node, which is how
loops are built: a model node can route back to itself after a tool runs,
until no further tool calls are requested.

## Checkpointing and threads

Compiling a graph with a checkpointer (such as `MemorySaver`) persists
state per thread, so a conversation can pause and resume on a later call
with the same thread id. This enables human-in-the-loop interrupts:
execution stops, a human reviews or edits state, then execution resumes
from the checkpoint.

## Streaming

LangGraph can stream state snapshots, node updates, or individual tokens
while a graph runs. Use streaming modes to show progress in UIs and to
surface tool calls as they happen.
