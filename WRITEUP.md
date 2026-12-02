# Research Assistant Agent: Write-up

## 1. Architecture

```mermaid
graph TD
    START([start]) --> planner
    planner --> researcher
    researcher --> tools["tools<br/><small>web_search, document_retrieval</small>"]
    tools --> evaluator
    evaluator -. research .-> researcher
    evaluator -. respond .-> responder
    evaluator -. handle_error .-> error_handler
    error_handler -. research .-> researcher
    error_handler -. respond .-> responder
    responder --> END([end])

    CP[("SQLite checkpointer<br/>state saved after every node,<br/>keyed by thread_id")]
    CP ~~~ planner
```

Dotted arrows are conditional edges. The routing function reads `next_action`, which the evaluator or error handler writes into the state.

| Node | Responsibility |
|---|---|
| **planner** | Rewrites the user's message into a self-contained topic (resolving "it" or "that" from earlier turns), splits it into 1–3 sub-questions, and resets the per-turn fields. |
| **researcher** | For the current sub-question, Claude picks which tool(s) to call and writes the queries. It returns an `AIMessage` with tool calls. |
| **tools** | LangGraph's `ToolNode`, which executes the tool calls. Exceptions become error `ToolMessage`s instead of crashing the run. |
| **evaluator** | Parses the results into findings and numbered sources, then decides: next sub-question, answer, or handle an error. |
| **error_handler** | Disables a failed tool for the rest of the turn, then retries the step with the remaining tool, moves on, or goes to the answer. |
| **responder** | Writes the answer from the evidence only, with `[n]` citations. Code appends the source list. |

**State** (`state.py`) has two kinds of fields. Conversation-level fields (`messages`, `sources`, `topic_history`) persist across turns. Turn-level fields (`plan`, `findings`, `errors`, `iterations`, ...) are reset by the planner. `sources` has a custom reducer that de-duplicates by URL, so a follow-up answer reuses citation [3] from an earlier turn instead of renumbering.

## 2. Design decisions and trade-offs

**Plan → research loop → respond, instead of a single ReAct loop.** A ReAct agent decides everything in one prompt and can wander. Splitting the work makes each decision visible in the trace and testable on its own, and it keeps the number of LLM calls bounded. The cost is flexibility: the plan is fixed after the first step, so a surprising result early on can't change later sub-questions. A re-planning edge from the evaluator would fix that.

**Routing decisions live in state.** The evaluator writes `next_action` and the conditional edge just reads it. The decision logic stays in an ordinary function that I can unit test, and the routing function stays one line long.

**Citations are built by code, not by the LLM.** Claude only writes `[n]` markers. Code maps them to titles and URLs from sources that were actually retrieved, and drops any number that doesn't exist. That removes one common way agents hallucinate.

**BM25 instead of embeddings.** It has no extra dependencies or API calls, it's deterministic, and I can explain why something ranked first. The trade-off is that it matches words, not meaning ("car" won't find "automobile").

**Simulated web search.** A real search API would make the demo depend on a key, the network, and results that change from day to day. The corpus is a JSON file, so it's easy to swap `web_search` for Tavily or similar without touching the graph.

**Offline fallback for every LLM node.** Without a key, or when a Claude call fails, each node falls back to rule-based logic. Reviewers can run the project without a key, tests are free and deterministic, and an API failure degrades the answer instead of ending the conversation. The downside is two code paths per node to maintain.

**SQLite checkpointer.** `MemorySaver` would lose everything on restart. SQLite needs no server and shows real persistence. A multi-user deployment would use Postgres.

**Bounded loop.** `MAX_ITERATIONS = 6` caps researcher runs per turn, which protects against runaway cost and infinite loops.

## 3. What I'd improve with more time

1. **Re-planning.** Let the evaluator send the graph back to the planner when the findings show the plan was wrong.
2. **Hybrid retrieval.** Add embeddings and a vector store next to BM25, plus a reranker.
3. **A real web search** (e.g. Tavily) behind the same tool interface, with caching.
4. **Answer verification.** Add a checker node that confirms each cited claim is actually supported by its source before responding.
5. **Long-conversation memory.** Summarise old turns instead of truncating them, so long threads stay within the context window.
6. **Streaming tokens** in the CLI, and a small web UI.
7. **Evaluation.** Build a fixed set of questions with expected sources, scored on every change (citation accuracy, tool error rate, latency, cost).
8. **A "no research needed" route.** Right now every message goes through research. A planner decision to answer directly from the conversation would handle requests like "summarise what we discussed", which currently end in "no sources found".
9. **Parallel research.** Fan out sub-questions with LangGraph's `Send` API instead of researching them one by one.

## 4. Challenges I faced

**My fallback hid a bug.** The first runs with Claude looked fine, but the tool queries were word-for-word copies of the sub-questions, and Claude would normally write short keyword queries. When I printed the `errors` list from the state, I found that every researcher call was failing with a 400 error. Newer Claude models reject forced tool choice (`tool_choice="any"`), so my error handling had silently switched to the rule-based fallback every time. I fixed it by using automatic tool choice with an explicit prompt instruction. I also moved the planner from forced tool calling to `json_schema` structured output. After the fix, Claude chose tools on its own. For an internal-review question it called only `document_retrieval`. The lesson is that graceful degradation needs to be visible. That's why every fallback writes to `errors` in state, and the CLI shows it in `/state`.

**The outage trigger never reached the tool.** At first I simulated failures with a trigger phrase in the query. With Claude in the loop, the researcher rewrote queries into clean keywords and dropped the phrase, so the failure never happened. I replaced it with an environment flag that the tool checks on every call, which the CLI toggles with `/outage on`. With an LLM in the loop, you can't assume user text reaches the tools unchanged.
