# 06: Mock Interview Drill (drill-down chains)

How to use it: cover the answer, say yours **out loud** (2 minutes max), then compare. Each chain goes from L1 (surface) to L3 (deep), which mirrors how interviewers drill down.

---

## A. Similarity metrics

**A1 (L1). What's the difference between cosine similarity and dot product?**
Cosine measures only the angle; dot = cosine × ‖a‖ × ‖b‖, so it also rewards magnitude.

**A2 (L2). When do they give the same results?**
When the vectors are L2-normalised: then dot = cosine exactly, and L2 distance is a monotonic transform (‖a−b‖² = 2 − 2cos). So all three give the same ranking.

**A3 (L3). Then why would anyone use unnormalised dot product?**
When magnitude carries signal: recommender two-tower models (norm ≈ popularity/quality), and retrieval models trained with a dot-product objective (DPR, `msmarco-*-dot` models). Using cosine on those discards learned information. The risk is a bias toward high-norm items (long docs, popular items).

**A4 (L3). Your recall dropped after switching embedding models. What do you check?**
Did we re-index everything (old and new vectors are incompatible)? Is the index metric right for the new model (IP vs L2 vs cosine)? Are both queries and docs normalised? Are the query/passage prefixes required (e5/bge)? Did the dimension change? Is a hard-coded similarity threshold now miscalibrated? Re-run recall@k on the golden set.

**A5 (L2). Why do vector DBs prefer inner product?**
It's the cheapest op (no norms, no division), SIMD/GPU friendly, and with pre-normalised vectors it *is* cosine. FAISS has no cosine index: you normalise + `IndexFlatIP`.

**A6 (L3). Explain HNSW and its knobs.**
A multi-layer navigable small-world graph. Search starts at the sparse top layer and greedily descends. `M` = edges per node (memory/recall), `ef_construction` = build-time beam width (index quality), `ef_search` = query-time beam (recall vs latency). High memory; fast, high recall.

**A7 (L3). Why is a cosine similarity threshold of 0.8 not portable?**
Each model has a different score distribution (anisotropy: many models put all pairs into roughly 0.6 to 0.9). Calibrate the threshold per model on labelled pairs.

## B. Chunking

**B1 (L1). Why chunk at all?**
Embedding input limits, and more importantly one vector = one meaning. Big chunks dilute the embedding; small ones lose context. It also controls LLM context cost.

**B2 (L2). Name the strategies.**
Fixed-size, sliding window with overlap, recursive (paragraph → sentence), semantic (split on embedding-similarity drops), structure-aware (headers, AST, layout, tables), hierarchical parent-child / sentence-window, contextual enrichment, late chunking, proposition chunking.

**B3 (L3). What does overlap buy you and what does it cost?**
It catches facts that straddle boundaries. Cost: about size/(size−overlap) more chunks (20% overlap ≈ 1.25x storage and embedding cost) plus duplicate hits in the top-k (needs dedup/MMR).

**B4 (L3). How does semantic chunking work, and when is it not worth it?**
Embed each sentence, compute adjacent cosine distances, and split where the distance exceeds a percentile threshold, with a max-size guard. Not worth it for short or homogeneous docs, for huge corpora where ingestion cost matters, or where structure already gives clean boundaries (markdown headers). Benchmarks often show small gains over recursive splitting, so measure first.

**B5 (L3). Financial PDFs with tables: what do you do?**
Layout-aware parsing (Textract/Docling), keep each table as one chunk (or row-wise with headers repeated), store a markdown/HTML rendering of the table + a short LLM summary for embedding, add section/page metadata, and consider a text-to-SQL path for numeric queries.

**B6 (L3). How do you choose chunk size?**
By query type (factoid favours small, analytical favours large), the embedding model's trained length, and the context budget (k × size). Then empirically: a grid of 256/512/1024 × overlap 0/10/20%, measuring recall@k and MRR on a labelled set.

**B7 (L3). What is parent-child retrieval?**
Embed small child chunks for precise matching and return the larger parent section to the LLM. It resolves the precision-vs-context trade-off.

## C. Fine-tuning and distillation

**C1 (L1). Fine-tuning vs RAG?**
RAG adds knowledge at query time (fresh, citable, access-controllable). Fine-tuning changes behaviour, style, and format. Use fine-tuning for how, RAG for what.

**C2 (L2). How does SFT work?**
(prompt, response) pairs, next-token cross-entropy on the response tokens only, 1 to 3 epochs, a small learning rate, the model's chat template.

**C3 (L3). Explain LoRA mathematically.**
Freeze W₀, learn ΔW = B·A with B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}, r ≪ d. Output h = W₀x + (α/r)BAx. B is initialised to 0. For 4096×4096 with r=8: 65k vs 16.7M params. Adapters can be merged after training, so there is no inference overhead.

**C4 (L3). LoRA vs QLoRA?**
QLoRA quantises the frozen base to 4-bit NF4 (+ double quantisation, paged optimizers) and trains LoRA in bf16. It needs much less memory (7B on ~16 GB), runs slightly slower, with a tiny quality cost.

**C5 (L3). Why not fine-tune to add knowledge?**
Facts get learned unreliably, can increase hallucination (the model learns to answer confidently), can't be updated without retraining, give no citations, and can't be access-controlled. Use RAG.

**C6 (L3). What's DPO and when would you use it?**
Preference tuning on (prompt, chosen, rejected) without a reward model. Its loss raises the log-prob margin of chosen over rejected relative to a frozen reference. Use it after SFT to steer style, safety, or conciseness preferences.

**C7 (L1 → L2). What is distillation?**
A small student learns to mimic a large teacher. Classic: KL divergence between temperature-softened teacher and student distributions + CE on true labels, weighted, with a T² factor.

**C8 (L3). Why use soft labels / temperature?**
Soft probabilities carry "dark knowledge" about class similarity, which is a richer signal than one-hot. A higher T flattens the distribution and exposes more of that information.

**C9 (L3). How is LLM distillation usually done in practice?**
Sequence-level: generate teacher outputs (often with reasoning traces) for many prompts, filter by quality, SFT the student. No logits needed. Examples: Alpaca, Orca, DeepSeek-R1-distill. Watch the teacher's terms of use.

**C10 (L3). Cost-justify distillation for a classifier.**
Volume × tokens × price for the teacher vs a one-time labelling + training cost + cheap serving. Gate on student F1 within 1 to 2 points of the teacher on a human-labelled test set; cascade low-confidence cases to the teacher.

**C11 (L2). Full fine-tune memory for 7B?**
~16 bytes/param with Adam in mixed precision ≈ 112 GB + activations.

## D. Prompting and agents

**D1. Walk me through how you'd write the feature-vs-spam prompt.**
Role/context → one-line task → labels with inclusion/exclusion criteria → ordered decision rules for overlaps → an ambiguity label/fallback + confidence → few-shot on edge cases → strict JSON schema (reasoning before label) → delimited input + injection defence → temperature 0 + structured outputs.

**D2. Why add a third label when they asked for two?**
Real inputs include bugs, support questions, and praise. Forcing them into two labels creates systematic errors. Map "other" to human review if the business insists on two labels.

**D3. How do you know your prompt is good?**
A labelled eval set heavy on edge cases. Per-class precision/recall, a confusion matrix, error analysis, one change at a time, regression-run every version, versioned prompts.

**D4. Which error is worse here?**
A feature request lost as spam (a lost customer signal). So optimise spam precision, and quarantine spam instead of deleting it.

**D5. How do you get a reliable confidence score?**
Self-reported confidence is poorly calibrated. Use label-token logprobs, self-consistency voting (n samples), or a calibrated small classifier. Threshold for human review.

**D6. How do you defend against prompt injection in user messages?**
Delimiters + an explicit "data, not instructions" rule + few-shot injection examples + output schema validation + least-privilege tools + pre-filters. Note that no prompt defence is perfect, so constrain what actions the model can trigger.

**D7. How would you scale it to 1M messages a day cheaply?**
Rule-based pre-filters → a small model → escalation to a large model when confidence is low → later distil into a fine-tuned small classifier from logged, reviewed labels. Batch APIs, prompt caching for the static system prompt.

**D8. You used Claude/ChatGPT to write the prompt. Explain line 14.**
*(A common trap.)* Be able to justify every line: what failure it prevents, and what evidence (an eval miss) made you add it.

## E. RAG system design

**E1. RAG gives wrong answers. Debug it.**
Split retrieval from generation: was the gold chunk retrieved? If not: chunking, embeddings, add BM25, query rewriting, k, filters, ingestion. If yes: rerank, reduce noise, ordering (lost in the middle), grounding prompt, conflicting docs, model capability.

**E2. Why hybrid search? How do you fuse?**
Dense misses exact terms (IDs, names); BM25 misses paraphrase. Fuse with RRF: Σ 1/(60 + rank), which is rank-based so it needs no score normalisation.

**E3. Bi-encoder vs cross-encoder?**
A bi-encoder encodes separately (fast, precomputable); a cross-encoder reads the query and doc jointly (accurate, slow). Retrieve 50 to 100, then cross-encoder rerank to the top 5.

**E4. How do you evaluate RAG?**
Retrieval: recall@k, MRR, nDCG on labelled pairs. Generation: faithfulness, answer relevance, context precision/recall (RAGAS / LLM-as-judge), plus human spot checks and online feedback.

**E5. What is HyDE?**
Generate a hypothetical answer and embed it for retrieval. It bridges the question vs answer embedding gap. Costs an extra LLM call; risky if the hallucinated answer misleads.

**E6. Long-context models: is RAG dead?**
No: cost per query, latency, freshness, per-user access control, citations, and lost-in-the-middle. Long context is good for small corpora or for a final "read the whole retrieved doc" step.

---

## Live-coding rehearsal script (30 minutes, talk the whole time)
1. (2 min) Clarify: "Two labels or can I add 'other'? What's the cost of each error? Volume? Languages?"
2. (8 min) Write the system prompt section by section, **saying why** each section exists.
3. (5 min) Write JSON parsing + validation + retry.
4. (5 min) Write 10 test cases, at least 5 of them edge cases.
5. (5 min) Run, show the confusion matrix, pick one failure, fix the prompt, re-run.
6. (5 min) Production: pre-filters, routing tools, human review, monitoring, cost/distillation path.
