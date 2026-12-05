# 09: Orchestration, Concurrency, Failure Handling, Code

Agentic AI rubrics typically score **"Concurrency, orchestration, and failure handling"** and **"Implementation ability in the code editor"**, usually in the later questions of a round. Below are the most likely questions, each with a compact model answer (what → how → trade-off → failure mode).

> **Time budget:** 9 questions in about 45 minutes = **5 minutes each**. A single question that drags through 20 minutes of hint cycles means you never reach these. Use the 60-second answer shape at the bottom of this file.

---

## Q3. Single agent vs multi-agent: which orchestration pattern would you choose?

| Pattern | How | Use when | Cost / risk |
|---|---|---|---|
| **Single agent + tools** | One ReAct loop, many tools | < ~10–15 tools, one domain | Simplest; tool confusion when there are too many tools |
| **Prompt chaining / workflow** | Fixed steps in code (extract → classify → summarise) | The steps are known in advance | Predictable, cheap; not adaptive |
| **Router** | A classifier sends the request to a specialist prompt/agent | Distinct request types | Routing errors |
| **Orchestrator–workers (supervisor)** | A planner LLM splits the task and delegates to sub-agents, then merges | Open-ended, decomposable tasks (research) | More tokens; coordination errors |
| **Parallelisation** | Run independent subtasks at the same time, then aggregate (or vote) | Independent subtasks; self-consistency | Higher cost, lower latency |
| **Evaluator–optimiser** | A generator plus a critic in a loop until it passes | Clear quality criteria (code, writing) | Loops; needs a stopping rule |
| **Hierarchical / swarm** | Agents hand off to agents | Large enterprise flows | Hard to debug and observe |

**Model answer:** "Start with the simplest thing that works: a workflow if the steps are known, a single tool-using agent if not. Go multi-agent only when one context gets overloaded (too many tools, too many domains) or subtasks can run in parallel. Multi-agent costs more tokens and adds coordination failures, so I'd add tracing and per-agent evaluations."

## Q4. How do you run multiple tool calls concurrently, and what can go wrong?

- When the LLM returns **several independent tool calls in one turn** (parallel tool calling), run them with `asyncio.gather` or a thread pool, and **return all the results together** in the next message, each matched to its `tool_call_id`.
- **Bound concurrency** with a semaphore (rate limits, DB connections).
- **Per-call timeout** (`asyncio.wait_for`); `return_exceptions=True` so one failure doesn't cancel everything.
- **Dependent** calls (B needs A's output) must stay sequential, so let the model or the planner decide.
- What goes wrong: rate limiting (HTTP 429), race conditions on shared state (two tools writing the same record), partial failures, ordering bugs, mismatched result ids, runaway fan-out cost.

Demo: `code/async_tool_orchestration.py`.

## Q5. A tool call fails or hangs mid-agent-run. How do you handle it?

Layered failure handling:
1. **Timeouts** on every tool and LLM call.
2. **Retries with exponential backoff + jitter** for *transient* errors only (timeouts, 429, 5xx). Never retry 4xx validation errors.
3. **Idempotency:** retrying `create_order` must not create two orders, so use idempotency keys and check-then-act.
4. **Circuit breaker:** after N failures, stop calling the tool for a cool-down period, so a dead dependency doesn't stall every request.
5. **Feed the error back to the LLM as an Observation** ("Tool X failed: timeout") so it can choose another path, but **cap the attempts**.
6. **Fallbacks:** an alternative tool, a cached result, a smaller model, or a graceful "I couldn't complete X".
7. **Checkpointing / durable execution** for long workflows (LangGraph checkpointer, Step Functions, Temporal), so you can resume from the last good step instead of restarting.
8. **Human-in-the-loop** escalation for irreversible actions.
9. **Observability:** trace every step (LangSmith, OpenTelemetry, CloudWatch) with a trace id.

## Q6. How do you manage agent memory and context growth?

- **Short-term:** conversation history in the context window. It grows every ReAct step, so **trim** (keep the last N turns), **summarise** older turns, and **truncate large tool outputs** (store the full output, pass a summary or reference).
- **Long-term:** a vector store or DB of facts and preferences, retrieved per turn (RAG over memory).
- **Working state:** structured state outside the prompt (LangGraph state, a DB row) rather than relying on the model to remember.
- **Prompt caching** for the static prefix (system prompt + tool definitions) reduces cost and latency.
- Failure modes: context overflow, "lost in the middle", stale memory, leaking one user's memory to another (tenant isolation).

## Q7. How do you make an agent safe (guardrails)?

- **Least privilege:** tools get only the permissions they need; read-only by default.
- **Human approval** for destructive or irreversible actions (payments, deletes, emails).
- **Input guardrails:** prompt-injection detection, especially *indirect* injection from tool outputs, web pages and documents; treat them as data.
- **Output guardrails:** schema validation, PII redaction, policy filters (e.g. Bedrock Guardrails, NeMo Guardrails).
- **Budgets:** max iterations, tokens, cost and time per run.
- **Sandboxing** for code execution.
- **Audit logs** of every tool call.

## Q8. How do you evaluate an agent?

- **Final outcome:** task success rate on a test set of scenarios.
- **Trajectory:** did it call the right tools, with the right arguments, in a sensible order? How many steps, compared with the optimal path?
- **Tool-call accuracy:** precision/recall of tool selection; argument validity.
- **Efficiency:** latency, tokens, cost per task, iterations.
- **Robustness:** tool failures injected, adversarial inputs, prompt injection.
- **Methods:** golden datasets, LLM-as-judge with a rubric (calibrated against human labels), regression suite on every prompt/model change, online monitoring plus sampled human review.

## Q9 (likely code editor). Implement a ReAct loop / tool-calling agent

What they look for:
1. A **tool registry** (name → function + description/schema).
2. A **loop** with `max_iterations`.
3. **Parse** the model output (Action + JSON input, or native tool calls).
4. **Execute** the tool safely (try/except, timeout), and **append the Observation**.
5. **Terminate** on `Final Answer` or the limit, with a graceful fallback.
6. **Explain** each line while typing.

Solution: `code/react_agent.py`. Practise rewriting it from a blank file in 20 minutes.

Other likely code tasks: async parallel tool calls with timeouts and retries (`code/async_tool_orchestration.py`); an MCP server tool with progress (`code/mcp_progress_sampling_server.py`); a structured-output classifier (`code/classifier_agent.py`).

---

## Quick-fire definitions (be able to say each in one sentence)
- **Function / tool calling:** the model outputs a structured call (name + JSON arguments) matching a provided schema; *your code* executes it.
- **Agent:** an LLM in a loop that decides which actions to take, observes the results, and repeats until done.
- **Workflow vs agent:** in a workflow, code controls the path; in an agent, the LLM controls the path.
- **Plan-and-execute:** an LLM makes a full plan once, then executors run the steps, which means fewer LLM calls than ReAct.
- **Reflexion / self-critique:** the agent reviews its failed attempt and retries with lessons learned.
- **MCP vs function calling:** function calling is how a model asks to call a tool; MCP is a *standard protocol* for how tools are discovered and served to any host.
- **A2A (Agent-to-Agent):** a protocol for agents talking to other agents; MCP is agent-to-tool.
- **Temperature:** sampling randomness (0 = near-deterministic); this is a different "sampling" from MCP sampling!

---

## The 60-second answer shape (avoids "verbose and circular")

```
1. ANSWER FIRST (1 sentence):  "Stateless HTTP breaks sampling because sampling is server-initiated."
2. MECHANISM (2–3 sentences):   how it works, the message flow
3. TRADE-OFF / WHEN (1–2):      vs the alternative
4. FAILURE MODE + FIX (1–2):    what breaks in production, and how you'd handle it
5. STOP. Ask: "Want me to go deeper on any part?"
```

Rules:
- **Don't repeat the question back** or restart sentences ("so, so the, the…"). Pause silently instead.
- **If you don't know, say so in one line and reason aloud:** "I'm not certain of the exact term, but from first principles, a server-to-client message needs a persistent channel, so…". A wrong confident answer (like "sampling = testing samples") costs more than "I'm not sure, here's my reasoning."
- **After 2 hint cycles, close it out:** "I'll take that as my final answer on this one; can we move on?" so you reach more of the 9 questions.
- **Use the interviewer's hint words in your answer:** they are telling you the answer (e.g. "implicit, explicit, direct", "stateless connections break persistent streaming").
