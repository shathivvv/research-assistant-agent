"""
The agent's tools.

Tool 1 - `web_search`:          simulated web search over data/web_corpus.json
Tool 2 - `document_retrieval`:  retrieval over the local knowledge base in docs/

Both are LangChain `@tool` functions. The decorator reads the function's
signature and docstring and turns them into a JSON schema, which is what
lets an LLM "call" the tool: the model emits {"name": ..., "args": {...}}
and LangGraph's ToolNode runs the matching Python function.

Tools return a JSON string (a list of {title, url, content}) so the
researcher node can turn each result into a numbered, citable source.

Error handling: tools raise `ToolException` on failure. ToolNode catches it
and returns an error ToolMessage instead of crashing the graph, which the
evaluator node then sees and routes to the error handler.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import ToolException, tool

from .search_index import BM25Index, Document

ROOT = Path(__file__).resolve().parent.parent
WEB_CORPUS = ROOT / "data" / "web_corpus.json"
DOCS_DIR = ROOT / "docs"

# Setting SIMULATE_WEB_FAILURE=1 makes web_search fail, to demonstrate graceful
# error handling without waiting for a real outage. It's checked on every call,
# so the CLI's `/outage on` command can flip it mid-conversation.
# (A trigger phrase in the query doesn't work: the LLM rewrites queries.)
FAILURE_ENV = "SIMULATE_WEB_FAILURE"


@lru_cache(maxsize=1)
def _web_index() -> BM25Index:
    """Load the simulated web once and cache the index."""
    pages = json.loads(WEB_CORPUS.read_text(encoding="utf-8"))
    return BM25Index([Document(p["title"], p["url"], p["content"]) for p in pages])


@lru_cache(maxsize=1)
def _docs_index() -> BM25Index:
    """Index every markdown file in docs/. The first `# heading` is the title."""
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        first_line, _, body = text.partition("\n")
        title = first_line.lstrip("# ").strip() or path.stem
        docs.append(Document(title, f"docs/{path.name}", body.strip()))
    return BM25Index(docs)


def _format(results) -> str:
    return json.dumps(
        [{"title": d.title, "url": d.url, "content": d.content} for d, _ in results],
        ensure_ascii=False,
    )


@tool
def web_search(query: str) -> str:
    """Search the web for up-to-date, general information on a topic.

    Use for definitions, recent developments, industry trends, comparisons
    and anything not specific to our internal knowledge base.

    Args:
        query: A focused search query, e.g. "LangGraph checkpointers".
    """
    # Simulated network failure -> graceful error path.
    if os.getenv(FAILURE_ENV) == "1":
        raise ToolException("web_search failed: upstream search API timed out (simulated).")
    results = _web_index().search(query, k=3)
    if not results:
        # Not an exception: "no results" is a normal outcome the agent should reason about.
        return "[]"
    return _format(results)


@tool
def document_retrieval(query: str) -> str:
    """Retrieve passages from the internal knowledge base (company docs, notes, reports).

    Use for internal processes, project notes, architecture guidelines and
    anything that would live in a team's own documentation.

    Args:
        query: What to look for, e.g. "warehouse slotting guidelines".
    """
    results = _docs_index().search(query, k=2)
    if not results:
        return "[]"
    return _format(results)


# The list the graph binds to the LLM and gives to ToolNode.
TOOLS = [web_search, document_retrieval]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
