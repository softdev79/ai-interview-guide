# 02: Chunking Strategies

## Why chunking matters at all (open with this)
- Embedding models have a **max input length** (e.g. 512 tokens for many BERT-based models, 8191 for OpenAI v3).
- More important: **one vector per chunk = one "meaning"**. Embed a 20-page doc into one vector and the meaning gets averaged into mush, so retrieval precision collapses.
- **Too small**: chunks lose context ("it increased by 12%". What did?). **Too large**: diluted embeddings, irrelevant text in the LLM context, and higher token cost.
- Chunking is often the **single biggest lever on RAG quality**, bigger than switching embedding models.

The trade-off triangle: **retrieval precision** (small chunks) vs **context completeness** (large chunks) vs **cost/latency** (fewer, smaller chunks in the prompt).

---

## Strategy 1: Fixed-size chunking
**How:** split every N characters or tokens. Usually you count in **tokens** with the same tokenizer as the embedding model.
```
chunks = [tokens[i:i+N] for i in range(0, len(tokens), N)]
```
- ✅ Simple, fast, predictable chunk count, cost, and batch size.
- ❌ Cuts mid-sentence or mid-table. No respect for meaning.
- **Use when:** homogeneous unstructured text (transcripts, logs), baselines, very large corpora where speed matters.
- Typical size: 256 to 512 tokens.

## Strategy 2: Sliding window (fixed-size with overlap)
**How:** window of N tokens, stride S < N. Overlap = N − S.
```
for i in range(0, len(tokens), N - overlap): chunk = tokens[i:i+N]
```
- ✅ A fact that straddles a boundary appears whole in at least one chunk. Reduces "lost at the boundary" misses.
- ❌ **Storage and embedding cost go up by about N/(N−overlap)** (20% overlap ≈ 1.25x chunks). Duplicate content in results, so you need dedup. Still not semantic.
- **Use when:** narrative text where ideas flow across sentences. The default starting point.
- Typical: 10 to 20% overlap (e.g. 512 tokens with 50 to 100 overlap).

## Strategy 3: Recursive character / sentence-based
**How:** try to split on the largest natural separator first (`\n\n` paragraphs), then `\n`, then `. ` sentences, then spaces, recursively, until each piece is ≤ N. This is LangChain's `RecursiveCharacterTextSplitter`.
- ✅ Respects paragraph and sentence boundaries most of the time. Still size-bounded. A good general default.
- ❌ Variable chunk sizes. It doesn't understand topic shifts.
- **Use when:** general prose, articles, docs. **Best default for most projects.**

## Strategy 4: Semantic chunking
**How:**
1. Split into sentences.
2. Embed each sentence (or a window of 1 to 3 sentences).
3. Compute cosine similarity between consecutive sentences.
4. Break where similarity drops below a threshold (e.g. the 95th percentile of distances): that is a **topic shift**.
- ✅ Chunks are topically coherent, so embeddings are sharper and precision is higher.
- ❌ **Expensive**: you embed every sentence at ingestion time. Threshold tuning is needed. Chunk sizes vary a lot (needs a max-size guard). Gains over recursive splitting are sometimes small in benchmarks, so evaluate before adopting.
- **Use when:** long documents that mix topics (reports, interviews, meeting notes), and when quality matters more than ingestion cost.

## Strategy 5: Structure-aware / document-aware
**How:** use the document's own structure:
- **Markdown/HTML:** split by headers (`#`, `##`), keep the header path as metadata ("Billing > Refunds > EU").
- **PDF:** use layout parsing (Unstructured, AWS Textract, Azure Document Intelligence, LlamaParse) to detect titles, sections, tables, lists.
- **Code:** split by AST: function and class boundaries (tree-sitter).
- **Tables:** keep a table as one chunk (or row-wise with headers repeated). **Never split a table mid-row.**
- **Legal / policy:** split by clause or section numbers.
- ✅ Highest-quality chunks. Metadata enables filtering ("only section 4"). Chunks match how humans cite things.
- ❌ Needs a parser per format. PDFs are messy. More engineering.
- **Use when:** structured docs: manuals, contracts, API docs, codebases, FAQs (one Q&A pair = one chunk).

## Strategy 6: Hierarchical / parent-child (small-to-big)
**How:** index **small child chunks** (e.g. 128 tokens) for precise retrieval, but **return the larger parent** (e.g. 1024 tokens or the whole section) to the LLM.
- Variants: LlamaIndex "auto-merging retriever", LangChain `ParentDocumentRetriever`, "sentence window retrieval" (retrieve a sentence, return ±k sentences).
- ✅ Resolves the precision-vs-context trade-off directly.
- ❌ More storage and complexity. Parents can blow up the context budget.
- **Use when:** you need precise matching and full context, such as technical manuals or policies.

## Strategy 7: Contextual chunk enrichment
- **Contextual retrieval** (Anthropic, 2024): before embedding, prepend an LLM-generated 1 to 2 sentence summary that situates the chunk in the whole document ("This chunk is from ACME's Q2 2023 10-Q, discussing revenue growth…"). Reported to cut retrieval failures substantially, especially combined with BM25 and reranking. Cost: one LLM call per chunk at ingestion (cheap with prompt caching).
- **Metadata headers:** prepend the title and section path to each chunk text.
- **Late chunking** (Jina): embed the whole long doc with a long-context model first, then pool token embeddings per chunk, so each chunk vector "knows" the surrounding context.
- **Proposition / agentic chunking:** an LLM rewrites the text into atomic, self-contained facts. Very high quality, very expensive.

---

## Decision table (interviewers love "which would you pick for X?")

| Data | Strategy | Why |
|---|---|---|
| Chat transcripts / call logs | Fixed + overlap, or by speaker turn | Homogeneous, no structure |
| Blog posts, articles | Recursive (paragraph → sentence), 400 to 800 tokens | Natural paragraph boundaries |
| Markdown docs / wikis | Header-based + recursive inside sections | Preserve the section hierarchy as metadata |
| PDFs with tables (financial reports) | Layout-aware parse, tables as whole chunks, contextual headers | Splitting tables destroys meaning |
| Legal contracts | Clause/section-based + parent-child | Citations by clause; need full-clause context |
| Source code | AST-based (function/class) | Functions are semantic units |
| FAQ | One Q&A pair per chunk | Natural atomic unit |
| Long mixed-topic reports | Semantic chunking | Topic-coherent chunks |
| Product catalogue | One product per chunk + structured metadata | Filtering by attributes |

## How to choose chunk size (level 3)
- **Match it to the query type.** Factoid questions ("What's the refund window?") favour small chunks (128 to 256). Analytical or summarisation questions favour larger ones (512 to 1024).
- **Match it to the embedding model.** Don't exceed its trained length. Many models were trained on ~512 tokens and degrade beyond that, even if they accept more.
- **Context budget:** top_k × chunk_size must fit the LLM context with room for instructions and the answer. Example: k=5 × 512 = 2.5k tokens.
- **Evaluate empirically:** build ~50 to 100 question / gold-chunk pairs and measure **recall@k and MRR** for chunk sizes 256/512/1024 and overlap 0/10/20%. Pick the knee of the curve. *Saying this in the interview is what makes the answer sound senior.*

## Common chunking failure modes
1. A table split across chunks, so numbers lose their column headers.
2. Pronouns or references orphaned from their subject ("It was discontinued in 2021").
3. Headers or footers and page numbers repeated in every chunk, adding noise to embeddings.
4. Duplicate results from overlap filling the top-k. Fix with dedup or MMR (Maximal Marginal Relevance).
5. Chunk boundaries that ignore the tokenizer, so chunks get silently truncated by the embedding model.

## Two-minute spoken answer
> "The main strategies are fixed-size, sliding window with overlap, recursive splitting on natural separators, semantic chunking that splits on embedding-similarity drops, structure-aware chunking using headers, AST, or layout, and hierarchical parent-child retrieval. The core trade-off is that small chunks give precise embeddings but lose context, and large chunks keep context but dilute the embedding and cost more tokens. My default is recursive splitting at around 500 tokens with 10 to 15% overlap. Then I adapt to the data: header-based for markdown, AST for code, tables kept whole for financial PDFs, and parent-child when I need precise retrieval but full context for generation. I'd use semantic chunking for long mixed-topic documents, accepting the higher ingestion cost. I don't pick chunk size by intuition: I build a small labelled set of questions and their gold passages and compare recall@k across configurations."
