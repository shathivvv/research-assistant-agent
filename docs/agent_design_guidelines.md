# Internal guideline: designing AI agents

Our agents follow three rules. First, every agent is a graph with explicit nodes for planning, acting and responding, so behaviour is inspectable and testable. Second, every factual claim in an agent's output must cite a retrieved source; if no source supports a claim, the agent says it could not verify it. Third, agents must fail gracefully: a tool error is logged into state, the agent tries an alternative tool, and if nothing works it returns a partial answer that clearly states what is missing.

Agents should cap their research loop with an iteration limit to control cost and latency. Conversation state is persisted with a checkpointer keyed by thread id so users can ask follow-up questions.
