# 01: Cosine Similarity vs Dot Product vs Euclidean (L2)

## 1. Definitions (level 1)

For vectors **a**, **b** in ℝᵈ:

| Metric | Formula | Range | Higher = more similar? |
|---|---|---|---|
| Dot product (inner product) | `a·b = Σ aᵢbᵢ` | (−∞, ∞) | Yes |
| Cosine similarity | `a·b / (‖a‖ ‖b‖)` | [−1, 1] | Yes |
| Euclidean (L2) distance | `‖a − b‖ = √Σ(aᵢ−bᵢ)²` | [0, ∞) | No (lower = closer) |

Key identity: **`a·b = ‖a‖ ‖b‖ cos θ`**
So dot product = cosine × magnitude of a × magnitude of b.

## 2. Mechanism (level 2): what each one "cares about"

- **Cosine** looks only at **direction** (the angle). Magnitude is thrown away.
- **Dot product** looks at **direction and magnitude**. A long vector pointing roughly the right way can beat a short vector pointing exactly the right way.
- **L2** looks at **absolute position** in space. Sensitive to magnitude as well.

### The normalisation identity (memorise this)
If ‖a‖ = ‖b‖ = 1 (L2-normalised / unit vectors):
- `cos(a,b) = a·b`, so cosine and dot are **identical**
- `‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b = 2 − 2cos(a,b)`, so L2 gives the **same ranking** too (monotonic transform)

**So on normalised embeddings, all three metrics give the same nearest neighbours.** The choice only matters when vectors are *not* normalised.

Why vector DBs prefer dot / inner product on normalised vectors: it skips the two norm computations and the division per comparison, it's a single fused multiply-add (SIMD/GPU friendly), and you normalise once at index time instead of at every query.

## 3. When to choose which (level 3)

### Rule 1: Use the metric the embedding model was trained with
This is the most important answer. Embedding models are trained with a contrastive loss using a specific similarity function. Using a different one at query time degrades recall.

| Model family | Trained with | What to do |
|---|---|---|
| OpenAI `text-embedding-3-*` | Cosine (outputs are already unit-normalised) | Cosine or dot (identical) |
| Sentence-Transformers (most `all-MiniLM`, `all-mpnet`, `bge`, `e5`, `gte`) | Cosine | `normalize_embeddings=True`, then dot / IP |
| Cohere embed v3 | Cosine (normalised) | Either |
| Original DPR, some `msmarco-*-dot` models, ColBERT-style | **Dot product** | Use dot and **do not normalise** |
| Amazon Titan Embeddings | Normalised by default (`normalize: true`) | Cosine or dot |

Check the model card: Sentence-Transformers models literally list "Suitable score functions".

### Rule 2: When magnitude carries meaning, use dot product
- In **recommendation systems** (matrix factorisation, two-tower models), item vector magnitude often encodes **popularity or quality**. Dot product lets popular or high-quality items rank higher. Cosine would erase that signal.
- Some retrieval models learn to encode **document informativeness or confidence** in the norm. Longer, more relevant passages get larger norms.
- Downside: dot product has a **popularity / length bias**. Long documents or "hub" vectors can dominate results for every query.

### Rule 3: When magnitude is noise, use cosine
- For text semantic search, magnitude often correlates with **text length or token frequency**, not relevance. Cosine removes that bias.
- When mixing embeddings from documents of very different lengths.
- When you need a **bounded, interpretable score** for thresholds, for example "answer only if similarity > 0.8".

### Rule 4: L2 distance
- Natural for clustering (k-means minimises L2) and for some image or metric-learning embeddings trained with triplet loss on L2.
- On normalised vectors it's equivalent to cosine, so the question usually reduces to normalisation.

## 4. Worked example (do it by hand)

```
q  = [1, 1]          (query)
d1 = [1, 1]          ‖d1‖ = 1.41  (same direction, short)
d2 = [5, 3]          ‖d2‖ = 5.83  (slightly different direction, long)
```
- Cosine: cos(q,d1) = 1.0, cos(q,d2) = 8/(1.41×5.83) = 0.97, so **d1 wins**
- Dot: q·d1 = 2, q·d2 = 8, so **d2 wins**
- Normalise all vectors, then dot = cosine, so **d1 wins**

This is the classic interview demonstration: **the ranking flips depending on the metric when vectors aren't normalised.** Run `code/similarity_demo.py`.

## 5. Practical / production gotchas (shows real experience)

1. **Metric mismatch in the vector DB.** FAISS `IndexFlatL2` vs `IndexFlatIP`, pgvector `<->` (L2) vs `<#>` (negative inner product) vs `<=>` (cosine distance), Pinecone index `metric` fixed at creation, OpenSearch `space_type` (`l2`, `innerproduct`, `cosinesimil`). Choosing the wrong one silently hurts recall.
2. **Cosine in FAISS** = normalise vectors (`faiss.normalize_L2`) + `IndexFlatIP`. There is no separate "cosine index".
3. **Normalise both sides.** Index vectors and query vectors must both be normalised.
4. **Changing the embedding model means re-indexing everything.** The spaces are not compatible.
5. **Similarity thresholds don't transfer between models.** 0.8 cosine in OpenAI's space ≠ 0.8 in BGE's space. Many models have an **anisotropy** problem: all scores fall into a narrow band like 0.7 to 0.9. Calibrate thresholds on your own data.
6. **Matryoshka embeddings** (OpenAI v3, nomic): you can truncate dimensions (e.g. 3072 → 256), but you must **re-normalise after truncating**.
7. **Quantisation** (int8 or binary embeddings) mostly preserves ranking. Binary quantisation uses Hamming distance, then you rescore the top-k with full precision.

## 6. ANN indexes (follow-up territory)

Exact search is O(N·d) per query, which is too slow for millions of vectors. Approximate Nearest Neighbour (ANN) indexes trade a little recall for a large speedup:

| Index | Idea | Knobs | Trade-off |
|---|---|---|---|
| **HNSW** | Multi-layer proximity graph, greedy search from the top layer down | `M` (edges per node), `ef_construction`, `ef_search` | Best recall/latency; high memory; slow to build |
| **IVF** | k-means into `nlist` clusters, search only the `nprobe` nearest clusters | `nlist`, `nprobe` | Less memory, needs training, recall depends on nprobe |
| **PQ** (product quantisation) | Split vector into sub-vectors, quantise each against a codebook | `m`, `nbits` | Huge compression (e.g. 32x), some accuracy loss |
| **IVF-PQ** | Combine both | | Billion-scale |
| **DiskANN / ScaNN** | Disk-resident graph / anisotropic quantisation | | Very large scale |

Metric choice interacts with the index: HNSW and IVF support L2 and IP natively. For cosine, normalise and use IP.

**Maximum inner product search (MIPS)** with unnormalised vectors is harder than cosine/L2 because inner product isn't a true metric (no triangle inequality). That is another practical reason people normalise.

## 7. Two-minute spoken answer (practise this)

> "Dot product is cosine similarity scaled by both vector magnitudes. Cosine only measures angle. If embeddings are L2-normalised, they're mathematically identical, and Euclidean distance gives the same ranking too, since ‖a−b‖² = 2 − 2cos. So in practice the question is really whether to normalise, and the answer comes from how the embedding model was trained. Most sentence-embedding models, like OpenAI's text-embedding-3 or BGE, are trained with cosine, so I normalise and use inner product in the vector DB because it's cheaper. Dot product without normalisation is the right choice when magnitude carries signal, for example in recommender two-tower models where the norm encodes popularity, or for retrieval models like DPR that were trained with dot product. The risk with unnormalised dot is a bias toward long or popular items. The common production bug is a metric mismatch between the model and the index, which silently drops recall, so I always check the model card and evaluate recall@k after switching."
