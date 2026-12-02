import json

import pytest
from langchain_core.tools import ToolException

from research_agent.tools import document_retrieval, web_search


def titles(raw: str) -> list[str]:
    return [r["title"] for r in json.loads(raw)]


def test_web_search_ranks_relevant_page_first():
    assert "checkpointers" in titles(web_search.invoke({"query": "LangGraph persistence checkpointers"}))[0]


def test_document_retrieval_finds_internal_doc():
    assert titles(document_retrieval.invoke({"query": "warehouse slotting"}))[0].startswith("Warehouse slotting")


def test_off_topic_query_returns_empty_list_not_junk():
    assert json.loads(document_retrieval.invoke({"query": "banana bread recipe"})) == []


def test_simulated_outage_raises_tool_exception(monkeypatch):
    monkeypatch.setenv("SIMULATE_WEB_FAILURE", "1")
    with pytest.raises(ToolException):
        web_search.invoke({"query": "anything"})
