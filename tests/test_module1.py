"""Tests for Module 1 solutions (explicit fakes; no network, no ambient key)."""

import importlib.util
from itertools import cycle
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent.parent


def load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sol04 = load_module("m1_sol04", "solutions/04_lcel.py")
sol05 = load_module("m1_sol05", "solutions/05_tools.py")
sol06 = load_module("m1_sol06", "solutions/06_embeddings.py")
sol07 = load_module("m1_sol07", "solutions/07_rag.py")
sol08 = load_module("m1_sol08", "solutions/08_built_in_agent.py")
sol09 = load_module("m1_sol09", "solutions/09_context_memory.py")


def generic_fake(text: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=cycle([AIMessage(content=text)]))


def scripted_fake(tool_name: str, args: dict, final_text: str):
    model_class = sol05.ScriptedModel
    return model_class(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": tool_name, "args": args, "id": "call_1", "type": "tool_call"}
                    ],
                ),
                AIMessage(content=final_text),
            ]
        )
    )


def test_lcel_summary_and_triage():
    fake = generic_fake("Kernel failed to start.")
    assert sol04.summarize_text("anything", model=fake) == "Kernel failed to start."
    result = sol04.triage("anything", model=fake)
    assert set(result) == {"summary", "category"}
    assert all(isinstance(v, str) and v for v in result.values())


def test_manual_tool_loop():
    fake = scripted_fake("word_count", {"text": "one two three four"}, "It has 4 words.")
    result = sol05.run_tool_agent("count please", model=fake)
    assert result["answer"] == "It has 4 words."
    assert result["tool_calls"][0]["name"] == "word_count"
    assert result["tool_calls"][0]["result"] == 4


def test_load_split_and_search():
    docs = sol06.load_documents()
    assert {d.metadata["source"] for d in docs} == {
        "course-faq.md",
        "crewai-notes.md",
        "langgraph-concepts.md",
        "troubleshooting.md",
    }
    chunks = sol06.split_documents(docs, chunk_size=400, chunk_overlap=80)
    assert len(chunks) > len(docs)
    assert all(len(c.page_content) <= 400 for c in chunks)

    store = sol06.build_vector_store(chunks, embeddings=sol06.DeterministicEmbeddings())
    hits = sol06.search(store, "kernel doesn't exist error in Jupyter", k=1)
    assert hits[0][0].metadata["source"] == "troubleshooting.md"


def test_rag_format_and_answer():
    docs = sol07.load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    store = InMemoryVectorStore(sol07.DeterministicEmbeddings())
    store.add_documents(splitter.split_documents(docs))

    formatted = sol07.format_docs(docs[:1])
    assert formatted.startswith("[course-faq.md]")

    fake = generic_fake("The python3 kernel is missing. [troubleshooting.md]")
    answer = sol07.answer_question("Why kernel error?", store=store, model=fake)
    assert answer == "The python3 kernel is missing. [troubleshooting.md]"


def test_built_in_agent_with_scripted_fake():
    # sol08.ScriptedModel has the same bind_tools stub as sol05's.
    fake = sol08.ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "word_count",
                            "args": {"text": "one two three"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="That text has 3 words."),
            ]
        )
    )
    agent = sol08.build_agent(model=fake)
    assert sol08.ask_agent("how many words?", agent=agent) == "That text has 3 words."


def test_context_trim_summarize_prepare():
    history = sol09.build_demo_history()
    trimmed = sol09.trim_history(history, max_tokens=100)
    assert 0 < len(trimmed) < len(history)
    assert isinstance(trimmed[0], SystemMessage)

    fake = generic_fake("Summary: kernels and ports.")
    assert sol09.summarize_history(history, model=fake) == "Summary: kernels and ports."
    assert sol09.summarize_history([], model=fake) == ""

    short = [SystemMessage(content="sys"), HumanMessage(content="hi")]
    prepared_short = sol09.prepare_messages("next?", short, model=fake)
    assert len(prepared_short) == 3
    assert prepared_short[0].content == "sys"

    prepared_long = sol09.prepare_messages("next?", history, model=fake)
    assert prepared_long[0].content.startswith("Summary of earlier conversation:")
    assert isinstance(prepared_long[-1], HumanMessage)
