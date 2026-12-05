# AI Interview Guide

Study notes, model answers and runnable code for GenAI / Agentic AI interviews: RAG, embeddings and similarity, chunking, fine-tuning and distillation, prompt design, chain of thought and ReAct, MCP, and agent orchestration.

## What interviewers look for

| Area | Surface-level answer | Interview-ready answer |
|---|---|---|
| RAG overall flow | Can describe the pipeline | Explains **every design decision** inside it |
| Cosine vs dot product | "Both measure similarity" | Derives the relationship, knows when each one is correct, and what normalisation does |
| Chunking | "Split documents into pieces" | Names 5+ strategies, gives trade-offs, picks one for a given document type |
| Fine-tuning / distillation | Knows the umbrella terms | Explains how each works (loss, data, LoRA, teacher/student), when to use it, and what it costs |
| Hands-on agent (feature-ask vs spam) | Lets an AI tool write the prompt | Writes a structured prompt **from memory**, explains each part, and refines it based on failures |
| Communication | Long, circular answers | Structured answers: definition → mechanism → trade-off → example → when *not* to use |

The most common gap is **breadth without depth.** Each topic below is built to get you through 3 levels of "drill down" questions.

## The "3 levels deep" rule
For every concept, prepare answers to:
1. **What is it?** (one sentence)
2. **How does it work?** (mechanism, math, or algorithm)
3. **When would you choose it over X, and what does it cost?** (trade-offs, numbers, failure modes)

If you can't answer level 3, you don't know it yet.

## Folder contents

| File | Covers |
|---|---|
| [01_similarity_cosine_vs_dot.md](01_similarity_cosine_vs_dot.md) | Cosine, dot product, L2, normalisation, ANN indexes |
| [02_chunking_strategies.md](02_chunking_strategies.md) | Fixed, sliding window, recursive, semantic, structure-aware, parent-child, late chunking |
| [03_finetuning_vs_distillation.md](03_finetuning_vs_distillation.md) | SFT, LoRA/QLoRA, DPO, distillation, cost math, decision tree |
| [04_prompt_design_classifier_agent.md](04_prompt_design_classifier_agent.md) | **A common hands-on task** (classify feature requests vs spam), solved with every pattern explained |
| [05_rag_deep_dive.md](05_rag_deep_dive.md) | Hybrid search, reranking, query rewriting, RAG evaluation, failure modes |
| [06_mock_interview_qa.md](06_mock_interview_qa.md) | 40+ drill-down questions with model answers; use them for self-testing |
| [07_cot_vs_react.md](07_cot_vs_react.md) | **Agentic AI:** direct → CoT (3 types) → ReAct, 5 elements, termination, latency |
| [08_mcp_transports_sampling.md](08_mcp_transports_sampling.md) | **Agentic AI:** MCP stdio vs Streamable HTTP, progress/logging, sampling, stateless HTTP + load balancers |
| [09_agent_orchestration_failure.md](09_agent_orchestration_failure.md) | **Agentic AI:** orchestration patterns, concurrency, failure handling, memory, guardrails, evals, code task, 60-second answer shape |
| `code/react_agent.py` | ReAct loop from scratch solving the sample question in file 07 (offline) |
| `code/async_tool_orchestration.py` | Parallel tool calls, timeouts, retries + backoff, circuit breaker (offline) |
| `code/mcp_progress_sampling_server.py` | FastMCP server with progress, logs, sampling, and a `--stateless` flag that breaks them (needs `pip install "mcp[cli]"`) |
| `code/similarity_demo.py` | Proves cosine = dot on normalised vectors (runs offline, numpy only) |
| `code/chunking_demo.py` | Implements 4 chunkers from scratch (runs offline) |
| `code/mini_rag.py` | A small RAG system from scratch: chunk → embed → retrieve → rerank → prompt (runs offline) |
| `code/classifier_agent.py` | Feature-ask vs spam agent with a structured prompt, JSON output, eval harness |

Run the code:
```powershell
cd ai-interview-guide\code
python similarity_demo.py
python chunking_demo.py
python mini_rag.py
python classifier_agent.py            # offline: prints prompt + runs eval with a mock rule-based model
python classifier_agent.py --live     # calls a real LLM (needs OPENAI_API_KEY, optional OPENAI_BASE_URL / MODEL)
```

---

## Agentic AI round: 7-day sprint

Agentic AI rounds are often a separate interview from the RAG round. Two things most often sink them: **shaky fundamentals** (ReAct step order, what MCP sampling is, stdio vs HTTP) and **running out of time**, for example reaching only 2 of 9 questions because answers circle through hint cycles.

| Day | Learn | Build / drill |
|---|---|---|
| 1 | `07_cot_vs_react.md` §1–3 | Solve the 3 sub-questions by hand. Write a direct, an implicit-CoT and an explicit-CoT prompt for them |
| 2 | `07` §4–6 | Run `react_agent.py`, then rewrite it **from a blank file** in 20 minutes, talking aloud |
| 3 | `08_mcp_transports_sampling.md` §1–3 | Draw the host/client/server diagram and the message directions from memory |
| 4 | `08` §4–6 | Install the MCP SDK, run the server with and without `--stateless` in MCP Inspector, and watch progress/logs disappear |
| 5 | `09` Q3–Q5 | Run `async_tool_orchestration.py`; explain retries vs idempotency vs circuit breakers |
| 6 | `09` Q6–Q9 | Rewrite the ReAct loop with native tool calling (OpenAI `tools=`) |
| 7 | Full mock | 9 questions × 5 minutes each, with a timer, using the 60-second shape. Record yourself; cut every answer that runs over 2 minutes |

---

## 14-day plan (about 2 to 2.5 hours a day)

Each day has **Learn → Build → Explain out loud**. The "explain out loud" part builds communication skill. Record yourself on your phone and answer the day's questions in under 2 minutes each.

### Week 1: Depth on the core concepts

**Day 1: Vector similarity (a common weak spot)**
- Learn: `01_similarity_cosine_vs_dot.md`, all of it.
- Build: run `similarity_demo.py`. Change the vectors and predict the output *before* running it.
- Explain: "When would cosine and dot product give different rankings?" and "Why do most embedding models tell you to use cosine or normalise?"
- Check: you can write `cos(a,b) = a·b / (‖a‖‖b‖)` and explain why on unit vectors `‖a−b‖² = 2 − 2cos`.

**Day 2: Vector DBs and ANN**
- Learn: the ANN section of file 01 (HNSW, IVF, PQ) and the metric settings in FAISS, pgvector, Pinecone, and OpenSearch.
- Build: in `mini_rag.py`, change the metric from cosine to dot product with unnormalised vectors and see the ranking change.
- Explain: "Your vector DB returns bad results after you switched embedding models. What do you check?" (metric mismatch, normalisation, dimension, re-indexing)

**Day 3: Chunking I (fixed, sliding window, recursive)**
- Learn: the first half of `02_chunking_strategies.md`.
- Build: run `chunking_demo.py`. Change `chunk_size` and `overlap` and count the chunks.
- Explain: "Why add overlap? What does 20% overlap cost you?"

**Day 4: Chunking II (semantic, structure-aware, parent-child)**
- Learn: the second half of file 02, plus the decision table.
- Build: add a markdown-header chunker to `chunking_demo.py` yourself, without looking at the solution.
- Explain: "You have 10,000 PDFs of legal contracts, a codebase, and a FAQ page. Which chunking for each, and why?"

**Day 5: Fine-tuning**
- Learn: SFT, LoRA/QLoRA, and DPO in file 03. Memorise the LoRA parameter math.
- Explain: "Fine-tuning vs RAG vs prompt engineering. Give me the decision process."
- Check: you can compute the LoRA trainable parameters for a 4096×4096 matrix with r=8 (answer: 65,536 vs 16.7M).

**Day 6: Distillation**
- Learn: the distillation section of file 03 (soft labels, temperature, KL loss, response-based vs feature-based, synthetic-data distillation).
- Explain: "Your GPT-4-class classifier costs $40k a month. How do you cut that 10x?" (distil to a small model, with an eval gate)

**Day 7: Review and first mock**
- Answer all of Sections A to C in `06_mock_interview_qa.md` out loud with a timer. Mark anything you hesitated on and re-read it.

### Week 2: Prompt design and hands-on

**Day 8: Structured prompting patterns**
- Learn: `04_prompt_design_classifier_agent.md`, Part 1 (the 8 components).
- Build: write the classifier prompt **from a blank page** without looking. Then diff it against the reference.

**Day 9: The classifier agent, end to end**
- Build: run `classifier_agent.py`, then `--live`. Add 10 tricky test cases of your own (sarcasm, a bug report, a feature ask buried in a rant, a feature ask in Hindi, a promotional link that is also a feature ask).
- Explain: "Walk me through your prompt. Why is each section there?"

**Day 10: Prompt iteration and evaluation**
- Learn: Part 3 of file 04 (eval sets, confusion matrix, error analysis, prompt versioning).
- Build: find 2 failures, change the prompt, re-run, and show that the metrics improved. **This loop is exactly what interviewers want to see.**

**Day 11: RAG deep dive**
- Learn: `05_rag_deep_dive.md` (hybrid search, BM25, RRF, cross-encoder reranking, HyDE, RAGAS metrics).
- Build: run `mini_rag.py` and read every function.

**Day 12: Build a RAG pipeline from scratch, timed**
- Build: in 60 minutes, without looking, write chunk → embed → store → retrieve → prompt → answer over a folder of your own notes or one of your projects.
- Explain: narrate it as if the interviewer were watching.

**Day 13: Full mock**
- Do all of `06_mock_interview_qa.md` plus one live coding: the classifier agent in 30 minutes, talking throughout. Ask a friend, or ask Claude to play the interviewer and drill down three levels on each answer.

**Day 14: Weak spots and the "talk track"**
- Re-do anything you marked. Prepare a 60-second intro and a 2-minute walkthrough of one real project you built that names the specific chunking, metric, and prompting decisions you made.

---

## Communication template

For any conceptual question, answer in this order:
1. **One-line definition.**
2. **Mechanism**: how it works, with the formula if there is one.
3. **Trade-off**: when it's better or worse than the alternative.
4. **Concrete example** from a project you built.
5. **When not to use it / failure mode.**

Example for "cosine vs dot?":
> "Cosine measures the angle between vectors and ignores magnitude; dot product is cosine times both magnitudes. If the embeddings are L2-normalised, they give identical rankings, and dot is cheaper, so most vector DBs use inner product on normalised vectors. If they aren't normalised, dot product favours long-magnitude vectors, which is right only when the model was trained for dot product (some retrieval models like the original DPR, or models where magnitude encodes popularity or confidence). In my RAG project I normalised the embeddings and used inner product in FAISS. The failure mode is a metric mismatch: indexing with one metric when the model was trained with another silently degrades recall."

For hands-on tasks, **think aloud**: "First I'll define the labels precisely, then the edge cases, then the output format, then examples, then I'll test it on adversarial inputs."
