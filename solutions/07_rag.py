"""Solution 07 — RAG pipeline (see exercises/07_rag.py).

The store-building helpers are repeated from Lesson 06 so this file runs
standalone; the new content is the retriever -> prompt -> model chain.
"""

import hashlib
import math
import os
from itertools import cycle
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(find_dotenv())

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = ROOT / "data" / "course-docs"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
FAKE_ANSWER = (
    "The kernel error usually means the server that opened the notebook "
    "cannot find the python3 kernel — often a stale tab or a different "
    "server on port 8888. [troubleshooting.md]"
)


class DeterministicEmbeddings(Embeddings):
    """Offline embedding stand-in (see Lesson 06)."""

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


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return init_chat_model(MODEL_NAME, model_provider="google_genai")
    return GenericFakeChatModel(messages=cycle([AIMessage(content=FAKE_ANSWER)]))


def content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", "output_text"):
                parts.append(block.get("text", ""))
            elif getattr(block, "type", None) in ("text", "output_text"):
                parts.append(getattr(block, "text", ""))
        return "".join(parts)
    return ""


def extract_text(message) -> str:
    """LCEL step: AIMessage -> plain text (see content_to_text)."""
    return content_to_text(message.content)


def load_documents() -> list[Document]:
    docs = []
    for path in sorted(DEFAULT_DOCS_DIR.glob("*.md")):
        docs.append(
            Document(
                page_content=path.read_text(), metadata={"source": path.name, "path": str(path)}
            )
        )
    return docs


def build_default_store() -> InMemoryVectorStore:
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks = splitter.split_documents(load_documents())
    store = InMemoryVectorStore(get_embeddings())
    store.add_documents(chunks)
    return store


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata.get('source', '?')}] {d.page_content}" for d in docs)


def build_rag_chain(store: InMemoryVectorStore, model: BaseChatModel | None = None, k: int = 3):
    model = model or get_model()
    retriever = store.as_retriever(search_kwargs={"k": k})
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the question using only the context below. "
                "Cite sources like [file.md]. "
                "If the context does not contain the answer, say so.\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    return (
        {
            "context": RunnableLambda(lambda q: format_docs(retriever.invoke(q))),
            "question": RunnablePassthrough(),
        }
        | prompt
        | model
        | RunnableLambda(extract_text)
    )


def answer_question(
    question: str,
    store: InMemoryVectorStore | None = None,
    model: BaseChatModel | None = None,
) -> str:
    store = store or build_default_store()
    return build_rag_chain(store, model).invoke(question)


def main() -> None:
    store = build_default_store()
    print(answer_question("Why does Jupyter say the kernel doesn't exist?", store=store))
    print()
    print(answer_question("What process modes does CrewAI support?", store=store))


if __name__ == "__main__":
    main()
