"""Exercise 06 — embeddings & vector stores.

Complete the TODOs:
  1. load_documents: read .md files into Document(page_content=..., metadata={"source": name, ...})
  2. split_documents: RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
  3. build_vector_store: InMemoryVectorStore(embeddings), add_documents(chunks)
  4. search: store.similarity_search_with_score(query, k=k)

`DeterministicEmbeddings` (offline stand-in) and `get_embeddings` are provided.
Expected: the kernel query ranks troubleshooting.md first; the CrewAI query
ranks crewai-notes.md first.
"""

import hashlib
import math
import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: F401

load_dotenv(find_dotenv())

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = ROOT / "data" / "course-docs"
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


class DeterministicEmbeddings(Embeddings):
    """Provided offline embedding stand-in: hashed token counts, normalized."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in text.lower().split():
            digest = hashlib.md5(token.encode()).hexdigest()
            vec[int(digest[:8], 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings() -> Embeddings:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    return DeterministicEmbeddings()


def load_documents(paths: list[Path] | None = None) -> list[Document]:
    """TODO: default to sorted(DEFAULT_DOCS_DIR.glob("*.md")); read each file."""
    raise NotImplementedError("TODO: implement load_documents()")


def split_documents(
    docs: list[Document], chunk_size: int = 400, chunk_overlap: int = 80
) -> list[Document]:
    """TODO: RecursiveCharacterTextSplitter(...).split_documents(docs)."""
    raise NotImplementedError("TODO: implement split_documents()")


def build_vector_store(
    chunks: list[Document], embeddings: Embeddings | None = None
) -> InMemoryVectorStore:
    """TODO: create InMemoryVectorStore, add_documents(chunks), return it."""
    raise NotImplementedError("TODO: implement build_vector_store()")


def search(store: InMemoryVectorStore, query: str, k: int = 2) -> list[tuple[Document, float]]:
    """TODO: store.similarity_search_with_score(query, k=k)."""
    raise NotImplementedError("TODO: implement search()")


def print_hits(query: str, store: InMemoryVectorStore) -> None:
    print(f"query: {query!r}")
    for doc, score in search(store, query):
        snippet = " ".join(doc.page_content.split())[:140]
        print(f"  [{score:.3f}] {doc.metadata['source']}: {snippet}...")
    print()


def main() -> None:
    docs = load_documents()
    chunks = split_documents(docs)
    print(f"loaded {len(docs)} documents -> {len(chunks)} chunks")
    store = build_vector_store(chunks)
    print_hits("kernel doesn't exist error in Jupyter", store)
    print_hits("sequential or hierarchical process in CrewAI", store)


if __name__ == "__main__":
    main()
