# 07: Simple Prompting → Chain of Thought → ReAct

A classic opening question in Agentic AI interviews. Each section has **the concept**, then **common weak answers vs a strong answer**.

---

## 1. The question (solve it first; many candidates discuss techniques without ever solving it)

> "What is the total if I buy 7 items at $2 each with 20% off for orders over 5 items? Is 97 prime? What is the marathon pace for a 4-hour finish?" A single direct prompt gives inconsistent, often wrong answers.

| Sub-question | Steps | Answer | Best technique |
|---|---|---|---|
| Discounted total | 7 × $2 = $14 → 7 > 5, so 20% off → 14 × 0.8 | **$11.20** | CoT (steps) + **calculator tool** (ReAct) for exact arithmetic |
| Is 97 prime? | Check divisors up to √97 ≈ 9.8: 2, 3, 5, 7 don't divide it | **Yes, prime** | CoT works; a `is_prime()` code tool is guaranteed |
| 4-hour marathon pace | 42.195 km, 240 min → 240 / 42.195 = 5.688 min/km | **≈ 5:41 per km (≈ 9:09 per mile)** | ReAct: look up the marathon distance + calculator |

**Opening line in the interview:** "Let me first solve one by hand so we can see which steps fail with a direct prompt." Working through an example shows structured thinking immediately.

---

## 2. Why simple / direct prompting fails here

A direct prompt = instruction + question → answer in one shot, with no visible intermediate steps.

It fails on multi-step tasks because:
1. **No intermediate steps:** the model must produce the final number token by token without "scratch space". Each token is a fixed amount of computation, so it cannot do 3 dependent calculations before writing the first digit of the answer.
2. **Errors compound and stay hidden:** forgetting the "over 5 items" condition or applying the discount twice is invisible, and you can't debug it.
3. **LLMs are weak at exact arithmetic:** they predict likely tokens; they don't execute maths. 240/42.195 is easy to get slightly wrong.
4. **Missing knowledge:** the marathon distance (42.195 km) must come from memory, with no way to verify it.
5. **Sampling variance:** at temperature > 0, different runs take different implicit paths, hence "inconsistent".

Common weak answer: *"it fails because of creativeness."* That is not the cause. The cause is **no room for intermediate reasoning, no verification, and no tools**. Temperature 0 makes the output consistent, but still wrong.

---

## 3. Chain of Thought (CoT)

**What:** prompt the model to write intermediate reasoning steps before the final answer.
**Why it works:** each generated step becomes context for the next token, so the model gets "scratch memory" and decomposes the problem. It is still **one LLM call** with **no external tools**.

### The three types (interviewers often hint at these words)
| Type | How it's prompted | Example | Trade-off |
|---|---|---|---|
| **Direct** (no CoT) | "Answer with only the final number." | `Total: $11.20` | Cheapest, fastest, fewest tokens; worst accuracy on multi-step tasks; not auditable |
| **Implicit CoT** (zero-shot CoT) | Add "Let's think step by step." The model **decides its own steps**. Reasoning models (o-series, Claude extended thinking) also do this internally. | The model writes whatever steps it chooses | Big accuracy gain for one sentence; steps vary between runs; harder to parse; more tokens |
| **Explicit CoT** (structured / few-shot CoT) | **You define the steps** or give worked examples: "Step 1: subtotal. Step 2: check discount condition. Step 3: apply discount. Final:" | Same steps every time | Most consistent and auditable, easy to validate each step; rigid (steps must fit the task); longest prompt and output; needs examples |

**Direct vs explicit trade-off in one line:**
> "Direct is cheap and fast but guesses on multi-step problems; explicit CoT costs more tokens and latency but gives consistent, checkable steps. Use direct for simple lookups or classification, and explicit CoT when correctness matters and the steps are known."

Other CoT variants worth naming: **few-shot CoT** (Wei et al. 2022), **self-consistency** (sample 5 reasoning paths and majority-vote the answer), **Tree of Thoughts** (branch and evaluate alternatives), **least-to-most** (decompose into sub-questions first).

### CoT limitations (this leads to ReAct)
- It still does the arithmetic "in its head", so the steps can be right but the multiplication wrong.
- It can't fetch facts it doesn't know (the marathon distance), and it can hallucinate them confidently.
- The reasoning can be unfaithful: it looks right but isn't what actually drove the answer.

---

## 4. ReAct (Reason + Act)

**What:** an agent loop that interleaves **reasoning** with **tool calls**, using real tool results to decide the next step.
ReAct = CoT + tools + a loop. It is **not a type of CoT** (a common mix-up is "one type of chain of thought is ReAct").

### The loop (get the order right!)
```
Thought      → what do I need next?
Action       → which tool to call
Action Input → the arguments for that tool
Observation  → the tool's real result (inserted by YOUR code, not the model)
... repeat ...
Final Answer → stop
```
A frequent mistake is "thought → observe → action". **The correct order is Thought → Action → Observation.** The observation is the result *of* the action. Getting the order wrong signals that you haven't built one.

### The 5 elements of a ReAct prompt
1. **Thought:** reasoning about the current state and what's missing.
2. **Action:** the tool to use, chosen from a defined list.
3. **Action Input:** the arguments in a strict format (JSON).
4. **Observation:** the tool output, appended by the runtime.
5. **Final Answer:** the termination signal and the answer to the user.

The prompt also has to contain: **the tool descriptions** (name, purpose, argument schema), **the format specification**, and **the stopping rules**. Some courses count "tool definitions" as an element instead of "action input"; mention both.

### Why the termination condition matters
Without a clear stop:
- **Infinite loops:** the agent keeps calling the same tool, or re-verifies forever.
- **Cost explosion:** every iteration is another LLM call, and the context grows each time.
- **Latency:** the user waits; requests hit timeouts.
- **Unpredictable output:** the run ends because of `max_tokens`, not because the task is done.

Production termination guards:
- an explicit `Final Answer:` marker that your parser detects
- `max_iterations` (e.g. 5 to 10), then return a graceful fallback
- a wall-clock timeout and a token or cost budget
- loop detection (same action + same input twice → stop or change strategy)
- tool error limits (N consecutive failures → escalate or stop)

### Why ReAct adds latency compared with CoT
| CoT | ReAct |
|---|---|
| **1 LLM call** | **N sequential LLM calls** (one per Thought/Action step) |
| No tools | Plus tool execution time (APIs, DB, web) |
| Context read once | **Context grows every iteration**: each call re-processes the whole trace (prefill cost grows with N) |
| | Plus network round trips and parsing |

Steps are **sequential**, because each Thought depends on the previous Observation, so they can't be parallelised (unless the model issues independent tool calls in parallel).

Common weak answer: *"each iteration is evaluated by the LLM… attention layers…"*. The transformer-layer detail is irrelevant. The answer is **multiple sequential model calls + tool I/O + growing context**.

Mitigations: parallel tool calls, a smaller or faster model for routing steps, prompt caching of the static prefix, limiting iterations, plan-and-execute (plan once, then run the tools).

---

## 5. When to use each

| Technique | Use when | Example |
|---|---|---|
| Direct | Single-step, factual, classification, low latency | "Translate this", "Is this spam?" |
| Implicit CoT | Multi-step reasoning, steps vary by question | Logic puzzles, word problems |
| Explicit CoT | Multi-step and you know the steps; need consistency/audit | Pricing rules, eligibility checks |
| ReAct | Needs **exact computation, fresh or external data, or actions** | Calculator, search, DB lookup, booking |
| Plan-and-execute | Long multi-tool tasks; want fewer LLM calls | Research reports |

**For this assistant:** a router (or one ReAct agent) with tools `calculator`, `is_prime`, `lookup_fact`. Discount → explicit CoT to structure the rules + calculator for the maths. Prime → `is_prime` tool (deterministic). Marathon → lookup + calculator. Temperature 0, a max of 6 iterations.

Run `code/react_agent.py` to see this exact question solved by a ReAct loop.

---

## 6. Model 90-second answer for Q1 (memorise the shape)

> "A direct prompt asks the model to produce the final number in one shot. For multi-step problems like 7 × $2, then a conditional 20% discount, it has no scratch space, so it skips or merges steps, and LLMs aren't reliable at exact arithmetic anyway. That's why it's inconsistent.
>
> The first fix is chain of thought: make the model write the steps. Implicit CoT is 'think step by step', where the model picks the steps. Explicit CoT is where I define them: subtotal, check the 'over five items' condition, apply the discount. Explicit is more consistent and auditable but costs more tokens and is more rigid. Direct is cheapest but least accurate.
>
> CoT still does the maths in its head and can't look anything up, like the marathon distance. So I'd move to ReAct: a loop of Thought, Action, Action Input, Observation, ending in a Final Answer. My code executes a calculator or a prime-check tool and feeds the real result back. That gives $11.20, 97 is prime, and about 5:41 per km.
>
> The costs: ReAct makes several sequential LLM calls and the context grows each step, so it's slower and more expensive than CoT. It must have a termination condition (a Final Answer marker, max iterations, a timeout and loop detection), or it can loop forever and burn tokens."

---

## 7. Weak answers vs strong answers (quick diagnosis)

| Asked | Weak answer | Problem | Say instead |
|---|---|---|---|
| Simple → CoT → ReAct progression | Mixed the three together; "ReAct is good because thought, observation, action" | Didn't explain *why* each one is needed | Failure of each → the next technique fixes it (section 6) |
| Why simple prompts fail | "creativeness" | Wrong cause | No intermediate steps, no verification, no tools |
| 3 CoT types | "ReAct… training the model…" | Confused prompting with training | Direct / implicit / explicit + trade-off |
| 5 ReAct elements | 3 elements, wrong order | Order error = never built one | Thought, Action, Action Input, Observation, Final Answer |
| Termination | "action goes to user… predictable" | Didn't name a failure mode | Infinite loop, cost, latency; max_iterations, timeouts |
| Latency | Attention layers | Irrelevant mechanism | N sequential calls + tool I/O + growing context |
