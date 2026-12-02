# Research Assistant Agent (LangGraph)

A research assistant built with LangGraph. You give it a topic. It plans the research, calls tools to gather evidence, and answers with numbered citations. Conversations are saved to SQLite, so you can ask follow-up questions, quit, come back later and continue where you left off.

The sample knowledge base covers AI agents and manufacturing software (ERP, WMS, MES), with a simulated web plus a folder of internal company documents.

```
You: What is an MES and how does it relate to ERP?
[planner] topic: What a Manufacturing Execution System is and how it relates to ERP
           1. What is a Manufacturing Execution System (MES), and what are its core functions?
           2. How does an MES relate to and integrate with an ERP system?
[researcher] calls web_search(query='manufacturing execution system MES core functions')
[tools] web_search returned 3 result(s)
[evaluator] +3 new source(s) -> next: research
...
Assistant:
An MES is the shop-floor system that tracks and controls production in real time [1] ...

**Sources**
[1] Manufacturing execution systems (MES): the shop-floor layer - https://web.sim/mes-overview (via web_search)
```

## Features

| Requirement | How it's met |
|---|---|
| Research topic as input | Interactive CLI (`main.py`) |
| At least 2 tools | `web_search` (simulated web) and `document_retrieval` (internal docs), both BM25-ranked |
| Multi-turn conversation state | `messages`, `sources` and `topic_history` are kept per `thread_id`. Follow-ups like "what about *that*?" are resolved by the planner |
| Sources for answers | Inline `[n]` citations. The source list is built by code from real retrieved results, so it can't be hallucinated |
| At least 3 nodes | `planner`, `researcher`, `tools`, `evaluator`, `error_handler`, `responder` |
| Conditional edges | `evaluator` → research / respond / handle_error, and `error_handler` → research / respond |
| State persistence | `SqliteSaver` checkpointer. State survives restarts |
| Error handling | A failing tool is disabled for the turn, the step is retried with the other tool, and the answer tells the user. LLM failures fall back to rule-based logic |

## Setup

Requires Python 3.10+.

```powershell
git clone <your-repo-url> research-agent
cd research-agent
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### API key (optional)

```powershell
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

Put your Anthropic API key in `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

**Without a key the agent still works.** It runs in offline mode, using a rule-based planner and an extractive summariser instead of Claude. Offline answers are rougher, but the graph, tools, persistence and error handling are all the same.

## Usage

```powershell
python main.py                      # resume the "default" conversation
python main.py --thread project-x   # a separate conversation
python main.py --offline            # force offline mode
```

Commands inside the chat:

| Command | What it does |
|---|---|
| `/state` | Show what is saved for this thread: topics, sources, message count |
| `/new [name]` | Start a new conversation thread |
| `/outage on\|off` | Simulate a `web_search` outage to see the error handling |
| `/help` | List commands |
| `/quit` | Exit. The conversation is saved, and running again resumes it |

Example session:

```
What is an MES and how does it relate to ERP?
What results did our pilot see with it?          <- "it" = MES, finds the internal pilot notes
/outage on
How should we slot items in the warehouse?       <- web_search fails, answered from internal docs
/state
```

## Tests

```powershell
python -m pytest
```

There are 11 tests. They run offline (no key, no cost) in about 2 seconds and cover tool ranking, the multi-step plan, multi-turn memory, thread isolation, persistence across a restart, tool failure handling, "no results" honesty and the research loop limit.

## Project structure

```
research_agent/
  state.py         ResearchState: what is stored, and how updates merge (reducers)
  tools.py         web_search + document_retrieval (@tool functions)
  search_index.py  Small BM25 ranking engine shared by both tools
  nodes.py         planner, researcher, evaluator, error_handler, responder
  graph.py         StateGraph wiring, conditional edges, SQLite checkpointer
  llm.py           Claude client + offline switch
data/web_corpus.json   The simulated web (15 pages)
docs/*.md              Internal knowledge base (drop in more .md files to extend it)
tests/                 pytest suite
main.py                CLI
WRITEUP.md             Architecture, design decisions, trade-offs, challenges
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | (empty) | Enables Claude. Empty means offline mode |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Claude model to use |
| `RESEARCH_AGENT_OFFLINE` | (unset) | `1` forces offline mode |
| `SIMULATE_WEB_FAILURE` | (unset) | `1` makes `web_search` fail (same as `/outage on`) |
