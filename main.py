"""
Interactive CLI for the research agent.

    python main.py                      # continue the "default" conversation
    python main.py --thread project-x   # a separate conversation
    python main.py --offline            # force offline mode (no API calls)

As the graph runs, every node's output is printed live, so you can watch the
planner's sub-questions, the tool calls, the evaluator's routing decisions
and any error handling before the final answer appears.

Commands inside the chat:
    /state           show what's saved for this thread (topics, sources, messages)
    /new [name]      start a new conversation thread
    /outage on|off   simulate a web_search outage (demonstrates error handling)
    /help            show commands
    /quit            exit (the conversation stays saved; run again to resume)
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from research_agent.graph import DEFAULT_DB, build_graph, sqlite_checkpointer
from research_agent.llm import llm_enabled
from research_agent.tools import FAILURE_ENV

# Windows consoles default to cp1252; answers can contain any Unicode.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Minimal ANSI colours (supported by Windows Terminal, macOS and Linux).
DIM, BOLD, CYAN, YELLOW, RED, GREEN, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[31m", "\033[32m", "\033[0m"


def trace(node: str, update: dict) -> None:
    """Print a one-or-two-line summary of what a node just did."""
    update = update or {}
    tag = f"{CYAN}[{node}]{RESET}"
    if node == "planner":
        print(f"{tag} topic: {update.get('topic')}")
        for i, q in enumerate(update.get("plan", []), 1):
            print(f"{DIM}           {i}. {q}{RESET}")
    elif node == "researcher":
        for msg in update.get("messages", []):
            if isinstance(msg, AIMessage):
                for c in msg.tool_calls:
                    print(f"{tag} calls {BOLD}{c['name']}{RESET}(query={c['args'].get('query')!r})")
    elif node == "tools":
        for msg in update.get("messages", []):
            if isinstance(msg, ToolMessage):
                if msg.status == "error":
                    print(f"{RED}[tools] {msg.name} FAILED: {str(msg.content).splitlines()[0][:100]}{RESET}")
                else:
                    n = str(msg.content).count('"url"')
                    print(f"{tag} {msg.name} returned {n} result(s)")
    elif node == "evaluator":
        new = update.get("sources", [])
        print(f"{tag} +{len(new)} new source(s) -> next: {BOLD}{update.get('next_action')}{RESET}")
    elif node == "error_handler":
        print(f"{YELLOW}[error_handler] disabled for this turn: {update.get('unavailable_tools')} "
              f"-> next: {update.get('next_action')}{RESET}")
    elif node == "responder":
        for msg in update.get("messages", []):
            print(f"\n{GREEN}{BOLD}Assistant:{RESET}\n{msg.content}\n")


def show_state(app, config) -> None:
    """Print the persisted state for the current thread."""
    v = app.get_state(config).values
    if not v:
        print(f"{DIM}(nothing saved for this thread yet){RESET}")
        return
    print(f"{BOLD}Saved state for thread '{config['configurable']['thread_id']}':{RESET}")
    print(f"  messages stored : {len(v.get('messages', []))}")
    print("  topics so far   :")
    for i, t in enumerate(v.get("topic_history", []), 1):
        print(f"    {i}. {t}")
    print(f"  sources so far  : {len(v.get('sources', []))}")
    for s in v.get("sources", []):
        print(f"    [{s['id']}] {s['title']} ({s['tool']})")
    if v.get("errors"):
        print(f"  last turn errors: {v['errors']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph research assistant")
    parser.add_argument("--thread", default="default", help="conversation id (state is saved per thread)")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite file for saved conversations")
    parser.add_argument("--offline", action="store_true", help="don't call the LLM; use rule-based fallbacks")
    args = parser.parse_args()

    if args.offline:
        os.environ["RESEARCH_AGENT_OFFLINE"] = "1"

    app = build_graph(sqlite_checkpointer(args.db))
    config = {"configurable": {"thread_id": args.thread}}

    mode = "Claude" if llm_enabled() else "offline (rule-based)"
    print(f"{BOLD}Research Assistant{RESET}  mode: {mode}  thread: {args.thread}  (/help for commands)")
    saved = app.get_state(config).values
    if saved.get("messages"):
        print(f"{DIM}Resumed conversation: {len(saved.get('topic_history', []))} earlier topic(s). "
              f"Type /state to see them.{RESET}")

    while True:
        try:
            text = input(f"\n{BOLD}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue

        # ---- Commands --------------------------------------------------
        if text.startswith("/"):
            cmd, *rest = text.split()
            if cmd in ("/quit", "/exit"):
                break
            elif cmd == "/state":
                show_state(app, config)
            elif cmd == "/new":
                name = rest[0] if rest else f"thread-{uuid.uuid4().hex[:6]}"
                config = {"configurable": {"thread_id": name}}
                print(f"Switched to thread '{name}'.")
            elif cmd == "/outage" and rest and rest[0] in ("on", "off"):
                os.environ[FAILURE_ENV] = "1" if rest[0] == "on" else "0"
                print(f"Simulated web_search outage: {rest[0].upper()}")
            else:
                print(__doc__.split("Commands inside the chat:")[1])
            continue

        # ---- Run one turn of the graph ---------------------------------
        # Only the new message is passed in; everything else is loaded from
        # the checkpoint for this thread_id.
        try:
            for update in app.stream({"messages": [HumanMessage(text)]}, config, stream_mode="updates"):
                for node, data in update.items():
                    trace(node, data)
        except Exception as exc:  # last-resort guard: never lose the session to a crash
            print(f"{RED}Something went wrong: {type(exc).__name__}: {exc}{RESET}")

    print(f"{DIM}Conversation saved. Run again with --thread {config['configurable']['thread_id']} to resume.{RESET}")


if __name__ == "__main__":
    main()
