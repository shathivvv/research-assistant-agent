"""End-to-end tests of the compiled graph (offline mode, see conftest.py)."""

from langchain_core.messages import AIMessage, HumanMessage

from research_agent.graph import build_graph, memory_checkpointer, sqlite_checkpointer
from research_agent.nodes import MAX_ITERATIONS


def ask(app, thread: str, text: str) -> dict:
    cfg = {"configurable": {"thread_id": thread}}
    app.invoke({"messages": [HumanMessage(text)]}, cfg)
    return app.get_state(cfg).values


def answer(state: dict) -> str:
    return state["messages"][-1].content


def test_multi_step_query_plans_several_steps_and_cites_sources():
    app = build_graph(memory_checkpointer())
    s = ask(app, "t1", "What is an MES and how does it relate to ERP?")
    assert len(s["plan"]) == 2                       # planner split the question
    tool_rounds = [m for m in s["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    assert len(tool_rounds) == 2                     # researcher ran once per step (conditional loop)
    assert "**Sources**" in answer(s) and "[1]" in answer(s)


def test_state_is_kept_across_turns_on_the_same_thread():
    app = build_graph(memory_checkpointer())
    ask(app, "t2", "What is an MES and how does it relate to ERP?")
    s = ask(app, "t2", "What results did our pilot see with it?")
    assert len(s["topic_history"]) == 2
    assert "MES" in s["topic"]                       # "it" was resolved from the previous turn
    assert "mes_rollout_notes" in answer(s)          # internal pilot doc was found and cited
    assert sum(isinstance(m, HumanMessage) for m in s["messages"]) == 2


def test_threads_are_isolated():
    app = build_graph(memory_checkpointer())
    ask(app, "alice", "What is warehouse slotting?")
    s = ask(app, "bob", "What is predictive maintenance?")
    assert len(s["topic_history"]) == 1


def test_state_survives_a_restart(tmp_path):
    db = tmp_path / "state.sqlite"
    ask(build_graph(sqlite_checkpointer(db)), "t3", "What is LangGraph?")
    # A brand-new graph + checkpointer (as after a restart) sees the old conversation.
    fresh = build_graph(sqlite_checkpointer(db))
    s = ask(fresh, "t3", "How does it persist state?")
    assert len(s["topic_history"]) == 2
    assert s["sources"][0]["id"] == 1                # citation numbering continued, not restarted


def test_tool_failure_is_handled_gracefully(monkeypatch):
    monkeypatch.setenv("SIMULATE_WEB_FAILURE", "1")
    app = build_graph(memory_checkpointer())
    s = ask(app, "t4", "What are the warehouse slotting guidelines?")
    assert s["unavailable_tools"] == ["web_search"]  # circuit breaker tripped
    assert any("web_search" in e for e in s["errors"])
    assert "docs/warehouse_slotting_guidelines.md" in answer(s)  # still answered from docs
    assert "web_search failed" in answer(s)          # and told the user


def test_no_results_gives_honest_answer_instead_of_guessing():
    app = build_graph(memory_checkpointer())
    s = ask(app, "t5", "zebra migration quantum origami")
    assert "couldn't find" in answer(s)
    assert s["sources"] == []


def test_research_loop_is_bounded():
    app = build_graph(memory_checkpointer())
    s = ask(app, "t6", "What is ERP? What is MES? What is WMS? What is RAG? What is BM25?")
    assert s["iterations"] <= MAX_ITERATIONS
