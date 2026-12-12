# 07 — RAG pipeline

**Goals**

- Assemble index-time and query-time halves into one chain.
- Ground answers in fetched context with source citations and a refusal path.
- Reuse Lesson 06's store without rebuilding it per question in real code.

**Prerequisites:** Lesson 06 (embeddings/vector stores), Lesson 04 (LCEL dict composition).

> Companion notebook: [`notebooks/07-rag.ipynb`](../notebooks/07-rag.ipynb) ·
> Exercise: [`exercises/07_rag.py`](../exercises/07_rag.py) ·
> Solution: [`solutions/07_rag.py`](../solutions/07_rag.py)

## The pipeline in one picture

```text
index time:   files ──load──▶ chunks ──embed──▶ vector store
query time:   question ──retrieve(k)──▶ chunks ──format──▶ prompt ──model──▶ cited answer
```

Query time as an LCEL dict — the same input (the question string) feeds two
branches, then they merge into the prompt:

```python
def format_docs(docs) -> str:
    return "\n\n".join(f"[{d.metadata.get('source', '?')}] {d.page_content}" for d in docs)

rag_chain = (
    {
        "context": RunnableLambda(lambda q: format_docs(retriever.invoke(q))),
        "question": RunnablePassthrough(),
    }
    | prompt | model | RunnableLambda(extract_text)
)
```

`retriever.invoke(q)` is a similarity search; `format_docs` turns hits
into prompt context with `[source]` prefixes your citation instruction
can reference.

## The system prompt is the contract

```text
Answer using only the context below. Cite sources like [file.md].
If the context does not contain the answer, say so.
```

Two clauses doing real work: **citations** (verifiable claims, and a
debugging trail when retrieval fetched the wrong chunks) and **refusal**
(the model inventing beyond context is RAG's main failure mode). Retrieval
quality bounds everything: if the right chunk isn't in `context`, no
prompt fixes it — check hits before blaming the model (Lesson 06 notebook
does exactly this).

## Operational notes

- **Build the store once** at startup/index time and reuse it. The
  solutions rebuild per process for lesson simplicity; production code
  persists the index or loads it from the vector DB.
- **`k` is a cost/quality dial:** more chunks → better recall, more input
  tokens, more distraction. Start at 3–5.
- **Chunk metadata must survive** into `format_docs`, or citations die.

## Checkpoint questions

1. In the dict-input chain, why is `RunnablePassthrough` needed for the question?
2. Retrieval returns irrelevant chunks but the model answers confidently anyway — which prompt clause failed, and what else would you check first?
3. Why build the vector store once instead of inside `answer_question`?

## Next

[08 — Built-in agent](08-built-in-agent.md)
