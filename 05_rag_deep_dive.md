# 05: RAG Deep Dive (beyond "the overall flow")

Most candidates can explain the overall flow. This file covers the **drill-down layer** under each step.

```
INGEST:  load → parse/clean → chunk → (enrich: metadata, contextual header) → embed → index (vector + BM25)
QUERY:   query → (rewrite / expand / HyDE) → retrieve (hybrid) → fuse (RRF) → rerank (cross-encoder)
         → select top-n (dedup, MMR, fit token budget) → prompt (grounding + citations) → LLM → (verify) → answer
EVAL:    retrieval metrics + generation metrics + online feedback
```

## 1. Parsing and cleaning
- PDFs: text extraction loses layout. Use layout-aware parsers (Textract, Unstructured, LlamaParse, Docling) for tables and columns.
- Remove boilerplate (headers, footers, navigation), fix hyphenation, keep the page number and section title as **metadata** for citations and filtering.

## 2. Embeddings: choosing a model
- Criteria: retrieval quality on **your** domain (MTEB is a starting point, not the answer), dimension (storage cost = N × d × 4 bytes for fp32), max tokens, multilingual support, latency/cost, hosted vs self-hosted (data privacy).
- Storage example: 10M chunks × 1536 dims × 4 B ≈ **61 GB**. With 256-dim Matryoshka or int8 it's much smaller.
- Asymmetric models (e5, bge) need **prefixes** like `query:` / `passage:`, or an instruction. Forgetting them hurts recall.
- Domain mismatch, so you **fine-tune the embedding model** with contrastive loss (MultipleNegativesRankingLoss) on (query, positive) pairs. Often a bigger win than changing the LLM.

## 3. Retrieval
### Dense (vector) retrieval
Semantic match, handles paraphrase. Weak on exact terms: product codes, names, error IDs ("ERR-4032").

### Sparse / lexical: BM25
TF-IDF-like scoring with term-frequency saturation (k1) and length normalisation (b). Strong on exact keywords and rare terms; no semantics.

### Hybrid search (production default)
Run both, then fuse. **Reciprocal Rank Fusion (RRF):** `score(d) = Σ_r 1 / (k + rank_r(d))`, with k ≈ 60.
Why RRF: scores from BM25 and cosine are on different scales; RRF uses only ranks, so no normalisation is needed.
Alternative: a weighted sum of min-max normalised scores (`α·dense + (1−α)·sparse`).

### Metadata filtering
Pre-filter (filter, then search) vs post-filter (search, then filter, which can return fewer than k results). Use it for tenant isolation, dates, document type, and access control. **Access control in RAG is a common security follow-up.**

## 4. Query transformation
- **Query rewriting:** an LLM turns a conversational follow-up ("what about for EU?") into a standalone query using chat history. This is essential for chatbots.
- **Multi-query:** generate 3 to 5 paraphrases, retrieve for each, then fuse (RRF).
- **HyDE:** generate a hypothetical answer, embed *that*, and search. It closes the question-vs-answer embedding gap.
- **Decomposition:** split multi-hop questions into sub-questions.
- **Routing:** pick the index or tool (SQL vs vector vs web) based on the query.

## 5. Reranking
- **Bi-encoder** (embeddings): query and doc are encoded separately. Fast, precomputable, less precise.
- **Cross-encoder** (e.g. `bge-reranker`, Cohere Rerank, `ms-marco-MiniLM`): encodes the (query, doc) pair *together* with full attention between them. Much more accurate, but O(k) model calls per query, so you can't use it over the whole corpus.
- Pattern: **retrieve top 50 to 100 with hybrid search → rerank → keep the top 3 to 8.** Typically a large precision gain for tens of milliseconds.
- **MMR (Maximal Marginal Relevance):** balances relevance and diversity, which avoids five near-duplicate chunks.

## 6. Context construction and generation
- **Lost in the middle:** LLMs attend best to the start and end of the context. Put the best chunks first (and/or last) and don't stuff 30 chunks in.
- Token budget: system prompt + chunks + history + answer ≤ context window. More context ≠ better (noise, cost, latency).
- Grounding prompt: "Answer ONLY from the provided context. If the answer isn't there, say you don't know. Cite sources as [doc_id]."
- Wrap chunks in tags with IDs: `<doc id="3" source="refund_policy.pdf" page="2">…</doc>`.
- Prompt-injection risk: retrieved documents can contain malicious instructions (indirect injection). Treat them as data.

## 7. Evaluation (the depth signal most candidates miss)
### Retrieval metrics (need question → relevant chunk labels)
- **Recall@k:** the fraction of questions where a relevant chunk appears in the top-k. *The most important one*, because the LLM can't use what wasn't retrieved.
- **Precision@k**, **MRR** (mean of 1/rank of the first relevant result), **nDCG** (graded relevance, position-discounted), **Hit rate**.

### Generation metrics (RAGAS / TruLens / DeepEval style, often LLM-as-judge)
- **Faithfulness / groundedness:** is every claim in the answer supported by the retrieved context? (hallucination check)
- **Answer relevance:** does it address the question?
- **Context precision / context recall:** were the retrieved chunks relevant, and did they contain everything needed?
- **Correctness** against a reference answer when you have one.

### Process
Build a golden set (50 to 300 questions, synthetic + real, reviewed). Run it on every change (chunk size, model, prompt) as a regression suite. Online: thumbs up/down, citation clicks, "no answer" rate.

## 8. Failure-mode diagnosis (a great interview question: "RAG gives wrong answers, what do you do?")
Split the problem: **is it retrieval or generation?**
1. Check whether the right chunk was in the retrieved set.
   - **No → retrieval problem.** Chunking (fact split across chunks?), embedding model domain mismatch, missing exact-term matching (add BM25), metric/normalisation mismatch, query needs rewriting, k too small, metadata filter too strict, document not ingested or stale.
   - **Yes → generation problem.** Too much noisy context (rerank, reduce k), lost in the middle (reorder), weak grounding instruction, conflicting documents (add dates or recency), model too small, needs reasoning across chunks.
2. Fix, then re-run the eval set.

## 9. Advanced variants (name-drop with one-line explanations)
- **Agentic RAG:** an LLM decides when and what to retrieve, iteratively (a tool-calling loop).
- **GraphRAG:** build an entity/relationship graph + community summaries, good for "global" questions across a corpus.
- **Self-RAG / Corrective RAG (CRAG):** the model grades retrieved docs and its own answer, re-retrieving or using web search if they're poor.
- **Long-context vs RAG:** 1M-token windows reduce the need for RAG on small corpora, but RAG still wins on cost, latency, freshness, access control, and citations at scale. A hybrid is common.
- **Caching:** semantic cache of question → answer; prompt caching of a static system prompt and documents.

## 10. RAG vs fine-tuning (expect this question)
| | RAG | Fine-tuning |
|---|---|---|
| Updates knowledge | Instantly (re-index) | Re-train |
| Citations / traceability | Yes | No |
| Hallucination on facts | Lower (grounded) | Can increase |
| Teaches style / format / behaviour | Weakly | Strongly |
| Cost profile | Per-query retrieval + longer prompts | Upfront training + serving |
| Access control per user | Easy (filter) | Impossible inside weights |
They're complementary: fine-tune for behaviour, RAG for knowledge.
