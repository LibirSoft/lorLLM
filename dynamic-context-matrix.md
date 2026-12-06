# Dynamic Context Matrix (DCM)

> **Research proposal:** Representing long conversation history in Transformer-based LLMs as conversation-specific, fixed-size dynamic low-rank weight matrices instead of a growing KV cache.

## 1. Problem

In current Transformer architectures, model weights remain fixed during inference. Conversation history is kept inside the context window, and key/value representations of past tokens are stored in the KV cache.

As a conversation grows longer:

- KV cache memory consumption increases.
- In models using full attention, the attention cost of generating each new token increases.
- When the context window limit is reached, older information is dropped, summarized, or retrieved via an external retrieval mechanism.
- Accurate utilization of relevant facts within a long context is not always guaranteed.

Core question: **Can we train an LLM to read past conversation state from a fixed-size weight matrix rather than carrying the conversation history as a sequence of tokens?**

## 2. Proposed Approach

Repurpose LoRA from a traditional fine-tuning method into a conversation-specific working memory.

The goal here is not continual learning, user personalization, or permanent knowledge acquisition. The model's general knowledge and capabilities remain unchanged during inference; only the temporary state of the current conversation evolves.

The system consists of four main components:

| Component | Role | During inference |
|---|---|---|
| Base model | General language and reasoning capabilities | Frozen |
| Static LoRA | Teaches the model how to use parametric memory | Frozen |
| Memory Writer | Encodes new context into the existing memory | Weights frozen |
| Dynamic Context Matrix | Temporary working memory for the conversation | Mutable |

Static LoRA can be merged into the base model after training. The Dynamic Context Matrix, however, is never permanently merged into the base model. Each session owns its own matrices, and this state can be discarded once the session ends.

## 3. Architecture

```mermaid
flowchart TD
    X[New tokens] --> L[Bounded local context]
    L --> E[Memory Writer]
    M[Previous context matrix] --> E
    E --> N[Updated context matrix]
    N --> D[Dynamic LoRA branch]
    L --> F[Frozen LLM + Static LoRA]
    D --> F
    F --> Y[Output tokens]
    N -. Next update .-> M
```

### 3.1. Mathematical Formulation

For a linear layer with standard LoRA applied, the proposed operation is:

$$
y_t = W_{base}x_t + \frac{\alpha_s}{r_s}B_sA_sx_t + \frac{\alpha_d}{r_d}B_tA_tx_t
$$

- $W_{base}$: Original base model weights.
- $A_s, B_s$: Permanently trained Static LoRA matrices, frozen during inference.
- $A_t, B_t$: Temporary context matrices for the current conversation.
- $r_s, r_d$: Rank values of the respective adapters.
- $x_t$: Hidden state of the corresponding layer for the current token.

State represented by Dynamic LoRA:

$$
M_t = (A_t, B_t)
$$

Role of the Memory Writer:

$$
M_{t+1} = f_\theta(M_t, C_t)
$$

Here, $C_t$ denotes the incoming token block or the block evicted from the local context, and $\theta$ denotes the pre-trained weights of the Memory Writer.

This structure forms a recurrent state: computing the updated memory does not require re-reading the entire conversation.

### 3.2. Alternative: Fixed A, Dynamic B

Instead of updating both low-rank matrices, the $A$ matrix can be learned during training and then frozen:

$$
\Delta W_t = B_t A_{fixed}
$$

In this case, the Memory Writer only generates or updates the $B$ matrix. This approach can reduce per-session memory consumption and the complexity of the write mechanism, though it may limit memory representational capacity. Both approaches should be compared experimentally.

## 4. Training the Model

A standard LLM is not trained to use dynamic LoRA weights as working memory. Therefore, instead of running ordinary LoRA fine-tuning on conversational data at inference time, the model must first be taught **how to read from and write to this parametric memory**.

This stage does not require pretraining from scratch. An existing pretrained LLM can be kept frozen while Static LoRA and the Memory Writer are trained jointly.

### 4.1. Teacher–Student Distillation

The same pretrained model can serve as both Teacher and Student.

```mermaid
flowchart TD
    C[Full conversation context] --> T[Teacher: full context LLM]
    C --> E[Recurrent Memory Writer]
    E --> M[Dynamic context matrix]
    M --> S[Student: frozen LLM + Static LoRA]
    Q[Same query / recent tokens] --> T
    Q --> S
    T --> P[Teacher token distribution]
    S --> R[Student token distribution]
    P --> K[Distillation loss]
    R --> K
```

The Teacher sees the full conversation context. The Student attempts to produce the same response using only the dynamic context matrix and a small local context.

Example training objective:

$$
\mathcal{L} = \lambda_{KD}D_{KL}(p_T \parallel p_S) + \lambda_{LM}\mathcal{L}_{NTP}
$$

- KL divergence: Encourages the Student to match the Teacher's token probability distribution.
- Next-token prediction: Supports accurate generation of target tokens by the Student.

If needed, additional objectives for direct fact recall, retaining older facts, or correctly utilizing updated facts can also be included.

### 4.2. Recurrent Training

Learning to compress a single context block into a matrix is not enough. The model must learn to preserve information across many sequential memory updates.

```text
M0 = empty_memory
M1 = writer(M0, chunk_1)
M2 = writer(M1, chunk_2)
M3 = writer(M2, chunk_3)
...
Mn = writer(Mn-1, chunk_n)
```

During training, questions targeting earlier facts are asked at various steps. Gradients are propagated back to the Memory Writer and Static LoRA across an unroll of appropriate length. Since long unrolls increase training memory consumption, truncated backpropagation or gradient checkpointing can be used, and their impact on long-horizon recall should be measured separately.

Once training is complete, the Memory Writer and Static LoRA are frozen. At inference time, the goal is to require no gradient descent or optimizer—updating the session state solely through a forward pass.

## 5. Inference Flow

1. An empty context matrix is initialized for a new conversation.
2. The model begins normal token generation using a short local context.
3. When the local context approaches its limit, the oldest block of tokens is written into the current context matrix by the Memory Writer.
4. The processed older tokens are evicted from the local context and KV cache.
5. The model continues generation using the updated context matrix and the remaining local context.
6. When the conversation ends, the session matrix is discarded; permanent model weights remain untouched.

Important detail: When Dynamic LoRA changes, part of the existing KV cache may have been computed with older adapter weights. In the initial prototype, recomputing the KV cache for the remaining short local context after each memory update provides a safer baseline for correctness. In a later stage, cache invalidation overhead can be reduced through architectural improvements.

## 6. Memory Advantage

Hypothetical Transformer:

- 32 layers
- Hidden size: 4096
- 8 KV heads
- Head dimension: 128
- BF16 (2 bytes)
- Dynamic LoRA rank: 16
- Adapter applied to only one 4096 × 4096 linear matrix per layer

Standard KV cache:

$$
\text{KV bytes} = 2 \times L \times H_{KV} \times d_{head} \times T \times b
$$

Dynamic LoRA session state:

$$
\text{Memory bytes} = L \times r \times (d_{in} + d_{out}) \times b
$$

| Conversation length | Standard KV cache | Dynamic LoRA | LoRA + 512-token local KV cache |
|---:|---:|---:|---:|
| 8 Ki tokens | 1 GiB | 8 MiB | 72 MiB |
| 32 Ki tokens | 4 GiB | 8 MiB | 72 MiB |
| 128 Ki tokens | 16 GiB | 8 MiB | 72 MiB |
| 1024 Ki tokens | 128 GiB | 8 MiB | 72 MiB |

At the 128 Ki-token scale, the dynamic adapter state alone in this example is 2048× smaller than the KV cache. Even when including a 512-token local KV cache, total session memory shrinks by roughly 228×.

This is a theoretical storage calculation, not a measured benchmark result. Model weights, the Memory Writer, temporary activations, allocator overhead, and additional adapter targets are excluded. Moreover, it is not assumed that both methods represent the same amount of information with equal accuracy.

## 7. Expected Complexity

| Property | Full-Attention Transformer | Dynamic Context Matrix |
|---|---|---|
| Session memory | O(T) | O(1), with fixed rank and local window |
| Attention cost per new token | O(T) | O(w), with fixed local window |
| Access to history | Token-level attention | Parametric memory |
| Memory update | KV append | Learned recurrent update |
| Backpropagation at inference | None | Target: none |
| Permanent weight updates | None | None |
| Information storage | Explicit KV representations | Lossy, compressed representation |

$T$ denotes the total number of past tokens, and $w$ denotes the fixed local window length. Memory Writer execution, dynamic adapter operations, and KV cache recomputation costs must also be accounted for. Constant memory consumption alone does not guarantee faster inference.

## 8. Open Research Questions

- **Memory capacity:** How much useful information can a fixed-rank state store? Losslessly storing unbounded history in a finite state is impossible.
- **Memory interference:** To what extent are older facts degraded when new information is written?
- **Exact recall:** Can fine-grained details such as names, numbers, codes, random IDs, and verbatim text be recalled accurately?
- **Temporal reasoning:** Can the model tell when a fact was stated, whether it was later updated, or which speaker it belongs to?
- **Training stability:** Can a model trained on short memory-update chains generalize to much longer conversations?
- **Inference efficiency:** Does the overhead of the Memory Writer and cache refresh cancel out the savings from avoiding long-context attention?
- **Adapter placement:** Which projections—attention Q/K/V/O or MLP projections—are best suited for reading from parametric memory?
- **Session isolation:** Can different sessions share the same base model without observing each other's dynamic adapters?

## 9. Proof of Concept with RTX 5090

In the first stage, the goal should not be to obtain the strongest overall model, but to verify whether the memory mechanism actually works.

| Component | Recommended starting point |
|---|---|
| GPU | RTX 5090, 32 GB VRAM |
| Base model | Qwen3-0.6B or Qwen3-1.7B |
| Base model precision | BF16 |
| Static LoRA rank | 32 |
| Dynamic LoRA rank | 16, 32, 64, 128 |
| Local context | 512 tokens |
| Memory update interval | 256 tokens |
| Training sequence | 4096–8192 tokens (depending on memory) |
| Framework | PyTorch + PEFT / custom dynamic linear layers |
| Training objective | Distillation + next-token prediction |

PEFT can be used for standard Static LoRA, while custom PyTorch layers may be required for differentiable, session-scoped Dynamic LoRA. This configuration is an experimental starting point rather than a measured VRAM guarantee.

### Experimental Stages

1. **Single-shot compression:** Convert a single token block into a context matrix and measure recall accuracy.
2. **Recurrent updates:** Write sequential token blocks into the same state and measure retention of earlier facts.
3. **Long-context extrapolation:** Evaluate on conversations longer than the training horizon (e.g., 32K, 100K).
4. **Performance:** Measure session memory, peak VRAM, memory update latency, first-token latency, and tokens/s.
5. **Ablation:** Compare Fixed A vs. Dynamic A/B, different ranks, adapter placement, and local window sizes.

### Baselines and Metrics

| Baseline | Description |
|---|---|
| Full context | Quality reference (within the model's supported length) |
| Sliding window | Fixed-size local context only |
| Context compaction | Replacing older tokens with textual summaries |
| Latent memory | Fixed number of learned memory tokens / latent state |
| Dynamic Context Matrix | Proposed low-rank parametric memory |

Measurements: exact-match recall, semantic recall, multi-hop reasoning, accuracy under contradictory fact updates, quality degradation over long conversations, per-session memory, and inference cost. Whenever possible, baselines should also be compared under an equal memory budget.

## 10. Related Work

This proposal is expected to overlap substantially with prior literature. Before claiming novelty, the architectures and training methods of these works should be compared in detail:

- [Doc-to-LoRA — Sakana AI](https://pub.sakana.ai/doc-to-lora/): Hypernetwork approach for converting context into low-rank weights.
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663): Neural memory approach updated during inference.
- [End-to-End Test-Time Training](https://github.com/test-time-training/e2e): Test-time training approach that encodes context into model weights.
- [Context as Low-Rank Weights: Bounded Parametric Dynamic Memory for Long-Context Modeling — PARADE](https://openreview.net/forum?id=ndegfU6uMP): Work that appears closely related to the proposed architecture. Since its full text and experimental results have not yet been verified, a detailed comparison has not yet been performed.

## 11. Core Hypothesis to Test

With an appropriate training pipeline and a learned Memory Writer, can a pretrained Transformer carry not the past conversation itself, but the representations needed to answer and reason over it inside temporary low-rank weights?

The goal of this approach is not necessarily to eliminate the physical context window entirely, but to establish a bounded working memory independent of total conversation length.

**The model's intelligence and permanent weights stay fixed. The only thing that changes over a conversation is its temporary working memory.**

The success criterion is achieving a better quality-to-cost trade-off than existing context compaction and memory methods under a fixed session memory budget.
