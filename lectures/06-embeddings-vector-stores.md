# 06 — Embeddings & vector stores

**Goals**

- Explain what an embedding buys you: similarity search over text by meaning-ish overlap.
- Load, chunk, embed, and store documents with `InMemoryVectorStore`.
- Know when the deterministic fake embedder is the right tool (tests, offline demos).

**Prerequisites:** Lesson 02 (models/messages). Companion data: [`data/course-docs/`](../data/course-docs/).

> Companion notebook: [`notebooks/06-embeddings.ipynb`](../notebooks/06-embeddings.ipynb) ·
> Exercise: [`exercises/06_embeddings.py`](../exercises/06_embeddings.py) ·
> Solution: [`solutions/06_embeddings.py`](../solutions/06_embeddings.py)

## Embeddings: text → vectors → nearest neighbors

An embedding model maps text to a vector such that similar texts land
close together. A vector store keeps those vectors with the source text
and answers "which chunks are closest to this query vector?" — that lookup
is the retriever RAG is built on.

```python
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector = embeddings.embed_query("kernel doesn't exist")
len(vector)  # 3072 (verified live for this course)
```

Details that matter:

- **The model must be named explicitly** — `GoogleGenerativeAIEmbeddings` has no default.
- Embeddings are usually **batched** (`embed_documents` sends many texts in
  one call) and far cheaper than generation; still, embed once at index
  time, never per query over the whole corpus.
- Query and documents must use the **same embedding model**. Mixing models
  (or dimensions) silently destroys ranking quality.

## Offline stand-in

With no Google key, course code swaps in a deterministic hashed-token
embedder (256-dim bag-of-words). It captures word overlap only — enough
for tests and offline demos, not semantic search. Live mode uses the real
embeddings above; notebook outputs make clear which mode ran.

## Load → chunk → store

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = [Document(page_content=path.read_text(),
                 metadata={"source": path.name}) for path in files]
chunks = RecursiveCharacterTextSplitter(
    chunk_size=400, chunk_overlap=80
).split_documents(docs)

store = InMemoryVectorStore(embeddings)
store.add_documents(chunks)
hits = store.similarity_search_with_score("kernel doesn't exist", k=2)
# [(Document(...metadata={"source": "troubleshooting.md"}...), 0.433), ...]
```

- **Metadata is your citation system.** `source` travels with every chunk
  into prompts (Lesson 07) and answers.
- **Chunk size/overlap is a quality knob, not trivia.** Too large: noisy
  contexts, wasted tokens. Too small: answers split across chunks. 400/80
  suits short docs like this course's; tune per corpus.
- `InMemoryVectorStore` keeps everything in RAM with cosine similarity
  (NumPy — now a course dependency). Production swaps: FAISS, pgvector,
  or a hosted vector DB — same `similarity_search` interface, different
  `add_documents` backend. Persistence is the main thing you give up here.

## Pitfalls

- **Embedding the query with a different model** than the documents.
- **No metadata** — uncited, undebuggable retrieval.
- **Rebuilding the index per question** in production code paths (fine in
  lessons, wasteful live).

## Checkpoint questions

1. Why must query and documents share an embedding model?
2. What does chunk overlap protect against?
3. When is the deterministic fake embedder preferable to the real one?

## Next

[07 — RAG pipeline](07-rag-pipeline.md)
