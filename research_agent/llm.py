"""
LLM access, with an offline fallback.

If ANTHROPIC_API_KEY is set (in the environment or .env), nodes use Claude.
Otherwise - or if RESEARCH_AGENT_OFFLINE=1 - `get_llm()` returns None and
each node uses a deterministic, rule-based fallback instead.

Why keep an offline mode?
  * Reviewers can clone and run the project without an API key.
  * Tests are fast, free and deterministic.
  * If the API fails mid-conversation, nodes degrade instead of crashing.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DEFAULT_MODEL = "claude-sonnet-5-5"


def llm_enabled() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY")) and os.getenv("RESEARCH_AGENT_OFFLINE") != "1"


@lru_cache(maxsize=4)
def _client(model: str):
    # Imported lazily so offline mode doesn't need the package to be importable.
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, max_tokens=1500, timeout=60, max_retries=2)


def get_llm():
    """Return a Claude chat model, or None when running offline."""
    if not llm_enabled():
        return None
    return _client(os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL))


def text_of(message) -> str:
    """Plain text of an AI message (Claude can return a list of content blocks)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
