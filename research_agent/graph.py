"""
Graph wiring: nodes + edges + checkpointer.

    START -> planner -> researcher -> tools -> evaluator
                            ^                     |
                            |---- "research" -----|          (more sub-questions)
                            |                     |---- "respond" ----> responder -> END
                            |                     |---- "handle_error" --> error_handler
                            |                                                  |
                            |------------------- "research" -------------------|  (retry with other tool)
                                                                               |-- "respond" --> responder

Two kinds of edges:
  * Normal edges (add_edge):              always go from A to B.
  * Conditional edges (add_conditional_edges): call a routing function on the
    state and go wherever it says. Here the routing decision is made by the
    evaluator / error_handler nodes and stored in `state["next_action"]`.

Persistence: the compiled graph is given a checkpointer. Every invoke must
pass {"configurable": {"thread_id": ...}}; state is loaded from and saved to
that thread, which is how conversations continue across turns and restarts.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .nodes import error_handler, evaluator, planner, researcher, responder
from .state import ResearchState
from .tools import TOOLS

DEFAULT_DB = Path(__file__).resolve().parent.parent / "research_agent_state.sqlite"


def route_next(state: ResearchState) -> str:
    """Routing function for conditional edges: read the decision a node made."""
    return state.get("next_action", "respond")


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Build and compile the research agent graph."""
    g = StateGraph(ResearchState)

    # ---- Nodes ----------------------------------------------------------
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    # ToolNode executes the tool calls in the researcher's AIMessage.
    # handle_tool_errors=True turns exceptions into error ToolMessages
    # instead of crashing the whole run.
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_node("evaluator", evaluator)
    g.add_node("error_handler", error_handler)
    g.add_node("responder", responder)

    # ---- Fixed edges ----------------------------------------------------
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "tools")
    g.add_edge("tools", "evaluator")
    g.add_edge("responder", END)

    # ---- Conditional edges (the agent's decisions) ----------------------
    g.add_conditional_edges(
        "evaluator",
        route_next,
        {"research": "researcher", "respond": "responder", "handle_error": "error_handler"},
    )
    g.add_conditional_edges(
        "error_handler",
        route_next,
        {"research": "researcher", "respond": "responder"},
    )

    return g.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: str | Path = DEFAULT_DB) -> SqliteSaver:
    """Checkpointer that writes state to a SQLite file, so it survives restarts."""
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(conn)


def memory_checkpointer() -> InMemorySaver:
    """In-RAM checkpointer (used by tests; lost when the process exits)."""
    return InMemorySaver()
