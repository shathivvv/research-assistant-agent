"""
Graph nodes.

    planner -> researcher -> tools -> evaluator --(research)-----> researcher
                                         |      --(respond)------> responder -> END
                                         |      --(handle_error)-> error_handler
                                                                     |--(research)--> researcher
                                                                     |--(respond)---> responder

Each node is a plain function: it takes the current ResearchState and
returns a dict with only the fields it wants to change.

Every LLM-backed node has a rule-based fallback that is used when there is
no API key, or when the LLM call itself fails (the failure is recorded in
`errors`, so it is visible, but the conversation keeps going).
"""

from __future__ import annotations

import json
import re
import uuid

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from .llm import get_llm, text_of
from .search_index import tokenize
from .state import Finding, ResearchState, Source
from .tools import TOOLS

MAX_ITERATIONS = 6       # hard cap on researcher runs per turn (cost / loop guard)
MAX_SUB_QUESTIONS = 3
MAX_FINDING_CHARS = 700  # keep evidence short so prompts stay small


# =========================================================================
# Helpers
# =========================================================================

def _latest_question(messages: list[AnyMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _dialogue(messages: list[AnyMessage], limit: int = 6) -> list[AnyMessage]:
    """User questions and final answers only - tool-call chatter is filtered out."""
    turns = [m for m in messages if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]
    return turns[-limit:]


def _transcript(messages: list[AnyMessage], max_chars: int = 400, last_answer_chars: int = 2500) -> str:
    """Render earlier turns as plain text for prompts (excluding the latest question).

    Older turns are truncated to keep prompts small, but the most recent answer
    is kept (nearly) whole - follow-ups usually refer to it.
    """
    earlier = _dialogue(messages)[:-1]
    lines = []
    for i, m in enumerate(earlier):
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        limit = last_answer_chars if i == len(earlier) - 1 else max_chars
        lines.append(f"{role}: {str(m.content)[:limit]}")
    return "\n".join(lines) or "(no earlier turns)"


def _last_tool_batch(messages: list[AnyMessage]) -> list[ToolMessage]:
    """ToolMessages produced by the most recent tools-node run."""
    batch = []
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            batch.append(m)
        elif isinstance(m, AIMessage) and m.tool_calls:
            break
    return list(reversed(batch))


def _available_tools(state: ResearchState):
    blocked = set(state.get("unavailable_tools", []))
    return [t for t in TOOLS if t.name not in blocked]


def _step_has_findings(findings: list[Finding], sub_question: str) -> bool:
    return any(f["sub_question"] == sub_question for f in findings)


def _advance(state: ResearchState, step: int) -> dict:
    """Move to the next sub-question, or to the responder if we're done / out of budget."""
    step += 1
    more = step < len(state.get("plan", []))
    budget_left = state.get("iterations", 0) < MAX_ITERATIONS
    return {"current_step": step, "next_action": "research" if (more and budget_left) else "respond"}


# =========================================================================
# Node 1: planner
# =========================================================================

class Plan(BaseModel):
    """Structured output the planner asks Claude for."""

    topic: str = Field(description="The user's request rewritten as a self-contained research topic. "
                                   "Resolve references like 'it' or 'that' using the earlier conversation.")
    sub_questions: list[str] = Field(description="1-3 focused sub-questions, each answerable with one search. "
                                                 "Use a single sub-question for simple requests.")


PLANNER_PROMPT = """You are the planning step of a research assistant.
Read the conversation and the user's latest message, then:
1. Rewrite the latest message as a self-contained research topic, resolving any
   references to earlier turns ("it", "that", "the second point", ...).
2. Break it into 1-3 focused sub-questions that can each be answered by one search.
   Keep simple questions as a single sub-question."""

# Words that suggest the question depends on an earlier turn.
FOLLOW_UP = re.compile(r"\b(it|its|that|this|those|these|them|they|above|previous|earlier|same)\b", re.I)


def _plan_offline(question: str, history: list[str]) -> Plan:
    """Rule-based planner: resolve follow-ups with the last topic, split compound questions."""
    topic = question
    if history and FOLLOW_UP.search(question):
        # Carry the previous topic forward so retrieval knows what "it" refers to.
        topic = f"{question} (in the context of: {history[-1]})"
    # Split compound questions: "What is X and how does it Y?" -> ["What is X", "how does it Y"].
    # The lookahead keeps the question word ("how") in the second part.
    parts = re.split(r"\?|;|\s+and\s+(?=(?:how|what|why|which|where|when)\b)|\bcompared (?:to|with)\b|\bvs\.?\s",
                     question, flags=re.I)
    parts = [p.strip(" ,.") for p in parts if p and tokenize(p)]
    # "how does *it* relate..." -> add the first part so the sub-question stands on its own.
    parts = parts[:1] + [f"{p} ({parts[0]})" if FOLLOW_UP.search(p) else p for p in parts[1:]]
    subs = parts[:MAX_SUB_QUESTIONS] or [question]
    if topic != question:  # add context words to each sub-question for better retrieval
        subs = [f"{s} ({history[-1]})" for s in subs]
    return Plan(topic=topic, sub_questions=subs)


def planner(state: ResearchState) -> dict:
    """Turn the user's message into a topic + sub-questions, and reset turn-level state."""
    messages = state["messages"]
    question = _latest_question(messages)
    history = state.get("topic_history", [])
    errors: list[str] = []

    llm = get_llm()
    plan = None
    if llm is not None:
        try:
            prompt = f"Earlier conversation:\n{_transcript(messages)}\n\nLatest message: {question}"
            # json_schema mode: Claude's native structured output (forced tool calling
            # is not supported on newer models).
            plan = llm.with_structured_output(Plan, method="json_schema").invoke([SystemMessage(PLANNER_PROMPT), HumanMessage(prompt)])
        except Exception as exc:  # network, auth, rate limit, bad output...
            errors.append(f"planner: LLM call failed ({type(exc).__name__}); used rule-based planner.")
    if plan is None or not plan.sub_questions:
        plan = _plan_offline(question, history)

    return {
        "topic": plan.topic,
        "plan": plan.sub_questions[:MAX_SUB_QUESTIONS],
        # Reset turn-level fields so a new question starts clean.
        "current_step": 0,
        "findings": [],
        "errors": errors,
        "unavailable_tools": [],
        "iterations": 0,
        "next_action": "research",
    }


# =========================================================================
# Node 2: researcher (decides which tools to call)
# =========================================================================

RESEARCHER_PROMPT = """You are the research step of a research assistant.
Call the tool(s) best suited to answer the sub-question:
- web_search: general knowledge, definitions, industry practice, trends.
- document_retrieval: internal company documents (our plants, pilots, internal reviews, guidelines).
You may call both if useful. Write short, keyword-rich queries.
Always respond with at least one tool call - never answer directly."""


def researcher(state: ResearchState) -> dict:
    """Emit an AIMessage containing tool calls for the current sub-question.

    The message is not executed here - the `tools` node (LangGraph's ToolNode)
    runs whatever tool calls this message contains.
    """
    step = state.get("current_step", 0)
    sub_q = state["plan"][step]
    tools = _available_tools(state)
    errors = list(state.get("errors", []))
    calls = []

    llm = get_llm()
    if llm is not None:
        try:
            # Note: newer Claude models reject forced tool_choice ("any"/"tool"), so we
            # use automatic choice + an explicit instruction, and fall back below if
            # the model still answers without calling a tool.
            response = llm.bind_tools(tools).invoke([
                SystemMessage(RESEARCHER_PROMPT),
                HumanMessage(f"Overall topic: {state.get('topic', '')}\nSub-question: {sub_q}"),
            ])
            allowed = {t.name for t in tools}
            calls = [c for c in response.tool_calls if c["name"] in allowed]
        except Exception as exc:
            errors.append(f"researcher: LLM call failed ({type(exc).__name__}); used default tool selection.")

    if not calls:
        # Offline / fallback: query every available tool with the sub-question.
        calls = [{"name": t.name, "args": {"query": sub_q}} for t in tools]

    for c in calls:
        c["id"] = f"call_{uuid.uuid4().hex[:12]}"  # unique id links each call to its ToolMessage
    msg = AIMessage(content=f"Researching step {step + 1}/{len(state['plan'])}: {sub_q}", tool_calls=calls)
    return {"messages": [msg], "iterations": state.get("iterations", 0) + 1, "errors": errors}


# =========================================================================
# Node 3: evaluator (reads tool results, decides where to go next)
# =========================================================================

def evaluator(state: ResearchState) -> dict:
    """Turn tool results into findings + numbered sources, then pick the next action."""
    step = state.get("current_step", 0)
    sub_q = state["plan"][step]
    known = {s["url"]: s["id"] for s in state.get("sources", [])}  # keep earlier citation numbers
    next_id = len(known) + 1

    findings = list(state.get("findings", []))
    new_sources: list[Source] = []
    errors = list(state.get("errors", []))
    failed = False

    for tm in _last_tool_batch(state["messages"]):
        if tm.status == "error":
            errors.append(f"{tm.name}: {str(tm.content).splitlines()[0]}")
            failed = True
            continue
        try:
            results = json.loads(tm.content)
        except json.JSONDecodeError:
            errors.append(f"{tm.name}: returned unreadable output.")
            continue
        for r in results:
            if r["url"] not in known:
                known[r["url"]] = next_id
                new_sources.append({"id": next_id, "title": r["title"], "url": r["url"], "tool": tm.name})
                next_id += 1
            findings.append({"sub_question": sub_q, "content": r["content"][:MAX_FINDING_CHARS],
                             "source_id": known[r["url"]]})

    update = {"findings": findings, "sources": new_sources, "errors": errors}
    if failed:
        update["next_action"] = "handle_error"   # don't advance; let the error handler decide
    else:
        update.update(_advance(state, step))
    return update


# =========================================================================
# Node 4: error_handler (graceful degradation)
# =========================================================================

def error_handler(state: ResearchState) -> dict:
    """A tool failed. Stop using it this turn, then retry the step with the
    remaining tools, move on, or go straight to answering with what we have."""
    step = state.get("current_step", 0)
    failed = {tm.name for tm in _last_tool_batch(state["messages"]) if tm.status == "error"}
    unavailable = sorted(set(state.get("unavailable_tools", [])) | failed)
    remaining = [t.name for t in TOOLS if t.name not in unavailable]

    update: dict = {"unavailable_tools": unavailable}
    step_ok = _step_has_findings(state.get("findings", []), state["plan"][step])
    if not step_ok and remaining and state.get("iterations", 0) < MAX_ITERATIONS:
        update["next_action"] = "research"        # retry this step with the other tool(s)
    else:
        update.update(_advance(state, step))       # we have something (or nothing left to try)
    return update


# =========================================================================
# Node 5: responder (writes the cited answer)
# =========================================================================

RESPONDER_PROMPT = """You are the final step of a research assistant.
Answer the user's latest message using ONLY the numbered evidence provided.
- Cite every claim inline with its source number, e.g. [2]. Never invent sources.
- If the evidence does not cover part of the question, say so plainly.
- Use the earlier conversation for context (the user may refer back to it).
- Be concise: one short intro sentence, then the key points as bullets.
- Do not write a sources list; it is appended automatically."""


def _best_sentences(text: str, query: str, n: int = 2) -> str:
    """Offline summariser: pick the n sentences sharing the most words with the query."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    q = set(tokenize(query))
    ranked = sorted(sentences, key=lambda s: len(q & set(tokenize(s))), reverse=True)[:n]
    return " ".join(s for s in sentences if s in ranked)  # keep original order


def _answer_offline(state: ResearchState) -> str:
    findings = state.get("findings", [])
    lines = [f"Here's what I found on: **{state.get('topic', '')}**", ""]
    for sq in state.get("plan", []):
        lines.append(f"**{sq}**")
        # Most relevant evidence first: rank by word overlap with the sub-question.
        q = set(tokenize(sq))
        hits = sorted((f for f in findings if f["sub_question"] == sq),
                      key=lambda f: len(q & set(tokenize(f["content"]))), reverse=True)[:2]
        if not hits:
            lines.append("- I couldn't find evidence for this part.")
        for f in hits:
            lines.append(f"- {_best_sentences(f['content'], sq)} [{f['source_id']}]")
        lines.append("")
    return "\n".join(lines).strip()


def responder(state: ResearchState) -> dict:
    """Write the final answer, attach a sources list, and record the topic."""
    findings = state.get("findings", [])
    errors = list(state.get("errors", []))
    by_id = {s["id"]: s for s in state.get("sources", [])}

    if not findings:
        answer = ("I couldn't find any sources on that topic in the available tools, "
                  "so I won't guess. Try rephrasing, or ask about a related topic.")
    else:
        answer = None
        llm = get_llm()
        if llm is not None:
            def label(sid: int) -> str:
                s = by_id[sid]
                return f"[{sid}] {s['title']} ({s['url']}, via {s['tool']})"

            evidence = "\n\n".join(f"{label(f['source_id'])}\n{f['content']}" for f in findings)
            # All sources from the whole conversation, so questions *about* earlier
            # sources ("which of those were internal?") can be answered.
            catalogue = "\n".join(label(i) for i in sorted(by_id))
            prompt = (f"Earlier conversation:\n{_transcript(state['messages'])}\n\n"
                      f"Latest message: {_latest_question(state['messages'])}\n\n"
                      f"Research topic: {state.get('topic', '')}\n\n"
                      f"All sources cited so far in this conversation "
                      f"(document_retrieval = internal docs, web_search = web):\n{catalogue}\n\n"
                      f"Evidence for this turn:\n{evidence}")
            try:
                answer = text_of(llm.invoke([SystemMessage(RESPONDER_PROMPT), HumanMessage(prompt)])).strip()
            except Exception as exc:
                errors.append(f"responder: LLM call failed ({type(exc).__name__}); used extractive summary.")
        if not answer:
            answer = _answer_offline(state)

    # Sources are appended by code, not written by the LLM, so citations can't be hallucinated.
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)} & by_id.keys())
    if cited:
        answer += "\n\n**Sources**\n" + "\n".join(
            f"[{i}] {by_id[i]['title']} - {by_id[i]['url']} (via {by_id[i]['tool']})" for i in cited)

    tool_errors = [e for e in errors if not e.startswith(("planner", "researcher", "responder"))]
    if state.get("unavailable_tools") or tool_errors:
        answer += ("\n\n_Note: " + ", ".join(state.get("unavailable_tools", [])) +
                   " failed during this turn, so this answer is based on the remaining sources._")

    return {
        "messages": [AIMessage(content=answer)],
        "errors": errors,
        "topic_history": state.get("topic_history", []) + [state.get("topic", "")],
    }
