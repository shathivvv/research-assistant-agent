"""
Graph state for the research agent.

In LangGraph every node receives the current state and returns a *partial*
update (a dict with only the keys it changed). LangGraph merges that update
into the state. How a key is merged is decided by its "reducer":

  * No reducer  -> the new value simply overwrites the old one.
  * A reducer   -> a function (old, new) -> merged, e.g. append to a list.

The whole state is saved by the checkpointer after every node, keyed by a
`thread_id`. That is what lets a conversation continue across turns, and
even across program restarts (see graph.py).

Fields fall into two groups:
  1. Conversation-level  - survive across turns (messages, sources, history).
  2. Turn-level          - reset by the planner at the start of each new query
                           (plan, findings, errors, counters).
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Source(TypedDict):
    """A citable source the agent has used. `id` is the number shown as [n]."""

    id: int
    title: str
    url: str
    tool: str  # which tool found it: "web_search" or "document_retrieval"


class Finding(TypedDict):
    """One piece of evidence gathered for a sub-question."""

    sub_question: str
    content: str
    source_id: int  # points into ResearchState.sources


def merge_sources(existing: list[Source], new: list[Source]) -> list[Source]:
    """Reducer: add new sources, skipping any URL we've already cited.

    Keeping sources across turns means a follow-up answer can re-cite
    [1] from an earlier turn instead of renumbering everything.
    """
    seen = {s["url"] for s in existing}
    merged = list(existing)
    for s in new:
        if s["url"] not in seen:
            merged.append(s)
            seen.add(s["url"])
    return merged


# Where the evaluator decides to go next (used by the conditional edge).
NextAction = Literal["research", "respond", "handle_error"]


class ResearchState(TypedDict, total=False):
    # ---- 1. Conversation-level (persist across turns) -------------------
    # Full chat history: user questions, AI answers, tool calls and results.
    # `add_messages` appends new messages instead of overwriting the list.
    messages: Annotated[list[AnyMessage], add_messages]

    # Every source cited so far in this conversation, de-duplicated by URL.
    sources: Annotated[list[Source], merge_sources]

    # Topics researched in earlier turns; lets the planner resolve
    # follow-ups such as "how does *that* compare to X?".
    topic_history: list[str]

    # ---- 2. Turn-level (reset by the planner on each new question) ------
    topic: str               # the resolved research topic for this turn
    plan: list[str]          # sub-questions produced by the planner
    current_step: int        # index into `plan` the researcher is working on
    findings: list[Finding]  # evidence gathered this turn
    errors: list[str]        # tool / LLM errors this turn (for graceful handling)
    unavailable_tools: list[str]  # tools that failed this turn; not retried ("circuit breaker")
    iterations: int          # research loop counter, guards against infinite loops
    next_action: NextAction  # evaluator's routing decision
