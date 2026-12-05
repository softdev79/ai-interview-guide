# 03: Fine-tuning and Distillation (how, when, cost)

## 0. The decision ladder (start every answer here)
Always try the cheaper options first:

1. **Prompt engineering** (role, instructions, few-shot, output format). Hours, near-zero cost.
2. **RAG**: when the problem is **missing or changing knowledge**.
3. **Fine-tuning**: when the problem is **behaviour, format, style, or a narrow task** that prompting can't make reliable, or when prompts get too long or expensive.
4. **Distillation**: when a big model already works but is **too expensive or slow** at your volume.
5. **Pre-training / continued pre-training**: a new language or domain vocabulary at massive scale. Rarely justified.

> Memorable line: **"RAG teaches the model what to know; fine-tuning teaches it how to behave; distillation makes it cheap."**

| Need | Best tool |
|---|---|
| Knowledge that changes daily, citations needed | RAG |
| Consistent JSON / tone / domain-specific style | Fine-tune (SFT) |
| A classification task at 10M requests a day | Distil into a small model |
| Model refuses or is too verbose; prefers the wrong style | Preference tuning (DPO/RLHF) |
| Lower latency on edge devices | Distillation + quantisation |
| New facts the model must "know" without retrieval | Usually still RAG; fine-tuning is a poor way to inject facts (hallucination risk, no updates) |

---

## 1. Fine-tuning: how it works

### 1a. Supervised Fine-Tuning (SFT)
- **Data:** (prompt, ideal response) pairs. Typically 500 to 10k high-quality examples for a narrow task. **Quality beats quantity.**
- **Objective:** the same next-token prediction (cross-entropy) loss as pre-training, but **computed only on the response tokens** (prompt tokens are masked).
- **Training:** a few epochs (1 to 3), a small learning rate (1e-5 to 2e-4 for LoRA). Watch validation loss for overfitting.
- **Format:** use the model's chat template (system/user/assistant roles), the same template at inference.

### 1b. Full fine-tuning vs PEFT
**Full fine-tuning** updates all weights.
- Memory rule of thumb with Adam in mixed precision: **~16 bytes per parameter** (weights 2 + gradients 2 + fp32 master copy 4 + Adam m and v 8). So a 7B model needs about **112 GB** before activations, which means multiple A100s.
- Risk: **catastrophic forgetting** of general abilities. You store a full model copy per task.

**PEFT (Parameter-Efficient Fine-Tuning)** freezes the base model and trains a small number of new parameters.

### 1c. LoRA (Low-Rank Adaptation): know this cold
- Idea: the weight *update* ΔW needed for a task has **low intrinsic rank**. So instead of learning ΔW (d×k), learn **B (d×r) · A (r×k)** with r ≪ d.
- Forward pass: `h = W₀x + (α/r)·B·A·x`. W₀ is frozen. B is initialised to zero, so training starts from the original model.
- **Parameter math:** for a 4096×4096 attention matrix, full = 16.7M params. LoRA r=8 gives 4096×8 + 8×4096 = **65,536** (≈0.4%).
- Hyperparameters: **r** (rank, 4 to 64), **α** (scaling, often 2r), **target modules** (q_proj, v_proj, or all linear layers), dropout.
- ✅ Trains on 1 GPU. Adapter files are a few MB. Many adapters per base model (multi-tenant serving: LoRAX, vLLM multi-LoRA). Can be merged into the weights for zero inference overhead. Less forgetting.
- ❌ Slightly below full fine-tuning on hard tasks. Too low a rank underfits.

### 1d. QLoRA
- Quantise the frozen base model to **4-bit (NF4)**, train LoRA adapters in bf16 on top. Plus double quantisation and paged optimizers.
- A 7B model fine-tunes on **one ~16 to 24 GB GPU**. A 65B model fine-tunes on one 48 GB GPU.
- Cost: slower training (dequantisation overhead), tiny quality drop.

### 1e. Preference tuning (alignment)
- **RLHF:** train a reward model on human preference pairs, then optimise the policy with PPO plus a KL penalty to the reference model. Powerful but complex and unstable.
- **DPO (Direct Preference Optimization):** skip the reward model. Train directly on (prompt, chosen, rejected) triples with a classification-style loss that increases the chosen-vs-rejected log-probability margin relative to a reference model. Simpler and stable; now the common default. Variants: ORPO, KTO, SimPO.
- **Use when:** SFT gives the right format but you want to steer *which* of several valid answers it prefers (tone, safety, conciseness).

### 1f. Fine-tuning cost model (have numbers ready)
- **Data cost:** often the biggest cost. Labelling 2k examples × ~2 min = ~65 person-hours. Or generate synthetic data with a strong model, then human-review a sample.
- **Compute:** LoRA on a 7 to 8B model with 5k examples ≈ 1 to 3 hours on one A100 (a few to tens of dollars). Managed APIs (OpenAI, Bedrock, Vertex) charge per training token.
- **Serving:** a self-hosted fine-tuned model needs GPU infrastructure (always-on cost). Managed fine-tuned models often have higher per-token prices or provisioned-throughput requirements (e.g. Bedrock custom models need Provisioned Throughput).
- **Maintenance:** re-tune when the base model updates; evaluation pipeline; drift monitoring.

### 1g. Failure modes
- Overfitting / memorisation (val loss rises, outputs repeat training examples).
- Catastrophic forgetting (general reasoning drops). Mix in general data, use LoRA.
- **Hallucination increases** when you fine-tune on facts the model didn't know: it learns to answer confidently without grounding.
- Train/inference template mismatch.
- Data leakage between train and eval.

---

## 2. Knowledge Distillation: how it works

### 2a. Core idea
Train a small **student** model to imitate a large **teacher** model. The student learns from the teacher's outputs, which carry more information than hard labels.

### 2b. Classic (Hinton 2015) logit distillation
- The teacher produces logits z_t. Apply **temperature T > 1** to soften them: `p = softmax(z / T)`.
- Soft labels reveal **"dark knowledge"**: e.g. the teacher says "cat 0.7, dog 0.25, car 0.0001", so the student learns that cats look like dogs, not cars.
- **Loss:** `L = α · CE(y_true, student) + (1 − α) · T² · KL(p_teacher^T ‖ p_student^T)`
  - The T² factor keeps gradient magnitudes comparable when T changes.
- Requires access to the teacher's **logits** (an open model, or you host it).

### 2c. Types
| Type | What the student matches | Example |
|---|---|---|
| **Response-based** | Teacher's output distribution / logits | Hinton KD, DistilBERT (partly) |
| **Feature-based** | Intermediate hidden states / attention maps | TinyBERT, FitNets |
| **Relation-based** | Relationships between samples or layers | |
| **Sequence-level / synthetic-data distillation** | Teacher's **generated text** (SFT on teacher outputs) | Alpaca, Vicuna, Orca, DeepSeek-R1 distilled Qwen/Llama models |

**For LLMs today, the most common form is sequence-level distillation:** generate a large dataset of prompts → teacher answers (optionally with reasoning traces), filter for quality, then SFT the student on it. It works with API-only teachers (no logits needed). **Check the teacher provider's terms of service**: many prohibit using outputs to train competing models.

DistilBERT: 40% smaller, 60% faster, keeps ~97% of BERT's GLUE performance. Combined loss of distillation + MLM + cosine embedding loss on hidden states.

### 2d. Distillation vs fine-tuning (they are often confused)
- **Fine-tuning** = adapting a model's weights to a task using *labelled data* (from anywhere).
- **Distillation** = transferring capability from a *teacher model* to a smaller student. The "labels" come from the teacher.
- Overlap: sequence-level distillation *is* fine-tuning the student on teacher-generated data. The distinction is the **goal** (compression and cost) and the **data source** (the teacher).

### 2e. When to distil
- High-volume, narrow task (classification, extraction, routing, an intent classifier like the feature-vs-spam agent!) where a frontier model works but costs too much.
- Latency SLAs (e.g. < 100 ms), on-device or edge deployment, data-residency needs (self-host the small model).
- **Not** when the task needs broad reasoning or open-ended knowledge: small students lose generality.

### 2f. Cost example (practise saying this)
> "We classify 5M support tickets a month with a large model at ~$3 per 1M input tokens and ~500 tokens per ticket, so about $7.5k a month input-only, with 1.5 s latency. I'd sample 50k tickets, have the large model label them with reasoning, have humans spot-check 1k, and fine-tune a ~1B or 3B model (or even a DeBERTa classifier) on the labels. One-time cost: a few hundred dollars of teacher calls plus a few GPU-hours. Serving on one small GPU costs a few hundred dollars a month with ~50 ms latency. The gate: the student must be within ~1 to 2 points of the teacher's F1 on a held-out human-labelled test set, and we route low-confidence cases back to the teacher (a cascade)."

### 2g. Related compression techniques (bonus)
- **Quantisation:** lower-precision weights (int8, int4: GPTQ, AWQ, GGUF). No retraining, about 2 to 4x memory reduction.
- **Pruning:** remove weights or heads.
- **Speculative decoding:** a small draft model proposes tokens, the big model verifies them. Same output, faster.
- **Model cascades / routing:** a cheap model first, escalate to the big model when unsure.

---

## 3. Two-minute spoken answers

**"Explain fine-tuning."**
> "Fine-tuning continues training a pre-trained model on task-specific data. Supervised fine-tuning uses prompt-response pairs with next-token cross-entropy loss computed only on the response tokens. Full fine-tuning updates every weight, which for a 7B model needs around 16 bytes per parameter, so over 100 GB of GPU memory, and risks catastrophic forgetting. So in practice I use LoRA: freeze the base weights and learn a low-rank update B·A, with rank around 8 to 16, which trains well under 1% of the parameters and produces a small adapter. QLoRA also quantises the base to 4-bit, so a 7B model fits on a single consumer GPU. After SFT you can do preference tuning with DPO on chosen/rejected pairs. I'd choose fine-tuning for consistent behaviour, format, or style on a narrow task, not to inject facts. Facts belong in RAG. The real cost is usually data curation and evaluation, not the GPU-hours."

**"Explain distillation."**
> "Distillation trains a small student model to mimic a large teacher. In the classic form, the student matches the teacher's temperature-softened probability distribution using a KL-divergence loss, combined with the normal cross-entropy on true labels. The soft labels carry 'dark knowledge' about which classes are similar. For LLMs the common form is sequence-level distillation: generate a large set of teacher outputs, filter them, and supervised-fine-tune the student on them. That works even with API-only teachers. I'd use it when a big model solves a narrow, high-volume task but is too slow or expensive, like a ticket classifier. The student can be 10 to 100 times cheaper with a small accuracy drop. The costs are generating and validating teacher data, and the student losing general capability, so I'd gate it on a held-out eval and keep a fallback to the teacher for low-confidence cases."
