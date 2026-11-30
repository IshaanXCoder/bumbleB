# 09 · Transformer block and full LM

**Handout §3.5, pp. 26–27** · [[00 Start Here]] · Previous: [[08 Causal multi-head self-attention]] · Next: [[10 Resource accounting]]

## 1. The block: eq. (15) and its second half

Each sublayer follows the same recipe: **RMSNorm → main operation → add the residual**. The handout writes the first half as

$$y = x+\operatorname{MultiHeadSelfAttention}(\operatorname{RMSNorm}(x))\tag{15}$$

and, following Figure 2, the second half is analogous. The full block, in execution order:

$$h = x+\operatorname{MHA}\bigl(\operatorname{RMSNorm}_1(x)\bigr),\qquad \text{out}=h+\operatorname{SwiGLU}\bigl(\operatorname{RMSNorm}_2(h)\bigr).$$

```mermaid
flowchart TD
    X["x · (B,T,D)"] --> N1["RMSNorm 1"]
    N1 --> A["Causal MHA + RoPE"]
    X --> P1(("+"))
    A --> P1
    P1 --> H["h"]
    H --> N2["RMSNorm 2"]
    N2 --> F["SwiGLU FFN"]
    H --> P2(("+"))
    F --> P2
    P2 --> Y["out · (B,T,D)"]
```

**Details that matter:**

- The second residual adds to **$h$**, not to $x$. The FFN's norm also reads **$h$**.
- The two RMSNorms are **separate modules** with separate gains.
- The residual adds the **un-normalized** stream. The norm output feeds only the sublayer.
- There is no dropout in this assignment.

### Problem (`transformer_block`) · 3 points

- **Accept at least:** `d_model`, `num_heads`, and `d_ff`. RoPE also needs `theta` and `max_seq_len`, or a shared RoPE module.
- **Submodules:** `RMSNorm(d_model)` ×2, causal MHA, and `SwiGLU(d_model, d_ff)`.
- **Test:** `adapters.run_transformer_block` → `uv run pytest -k test_transformer_block`. The adapter gives you a weights dictionary with specific key names. Map every key to the right parameter. A single swapped tensor gives right shapes and wrong numbers.
- **Deliverable:** block code that passes the test.

## 2. The full LM

Follow Figure 1 and the §3.1 description; the handout's "Section 3.1.0.1" means the *Token Embeddings* paragraph.

1. **Embedding**: `Embedding(vocab_size, d_model)` maps IDs `[B, T]` to `[B, T, D]`.
2. **`num_layers` blocks**, applied in order. Each block has its own weights and is stored in an **`nn.ModuleList`**. The RoPE tables can be shared.
3. **Final RMSNorm**: `RMSNorm(d_model)`, shape `[B, T, D]`.
4. **LM head**: `Linear(d_model, vocab_size)` with no bias, giving `[B, T, V]` **logits** (unnormalized, no softmax).

### Problem (`transformer_lm`) · 3 points

- **Accept** everything the block needs (`d_model`, `num_heads`, `d_ff`, plus `rope_theta`), and also:
  - `vocab_size: int`, which sets the embedding matrix shape (and the head's shape)
  - `context_length: int`, the maximum context, which sets the size of the RoPE sin/cos buffers
  - `num_layers: int`, the number of blocks
- **Test:** `adapters.run_transformer_lm` → `uv run pytest -k test_transformer_lm`.
- **Deliverable:** an LM module that passes the tests.

**Positions.** In a plain forward pass with no cache, the token positions are `arange(T)`, shared across the batch. Require $T\le$ `context_length`, because the RoPE tables do not go further.

## 3. Full shape trace on a toy model

Take $B=2$, $T=3$, $V=11$, $D=8$, $H=2$ (so $d_k=4$), $F=16$, and $L=2$. Here $F$ is deliberately small. The 8/3 rule gives 21.3, and the nearest multiple of 64 is 0, so toy configurations ignore the rule. Rounding up would give 64.

| Stage | Shape |
| --- | --- |
| Token IDs (`long`) | `[2, 3]` |
| After embedding | `[2, 3, 8]` |
| RMSNorm₁ output | `[2, 3, 8]` |
| Q, K, V after projection | `[2, 3, 8]` each |
| Q, K, V split into heads | `[2, 2, 3, 4]` each |
| Scores and probabilities | `[2, 2, 3, 3]` |
| Weighted values | `[2, 2, 3, 4]` |
| Merged + $W_O$ | `[2, 3, 8]` |
| $h$ after the first residual | `[2, 3, 8]` |
| SwiGLU gate and value branches | `[2, 3, 16]` each |
| Block output | `[2, 3, 8]` |
| After $L=2$ blocks and the final norm | `[2, 3, 8]` |
| Logits | `[2, 3, 11]` |

**Scaling question.** If you double $T$, the per-token tensors (`[B,T,D]`, `[B,T,F]`, `[B,T,V]`) double in size, while the attention score and probability tensors (`[B,H,T,T]`) grow **fourfold**.

## 4. Correctness checks beyond the official tests

| Check | How to run it | What it proves |
| --- | --- | --- |
| **Identity block** | Zero $W_O$ and $W_2$; the block output should equal its input exactly | The residual wiring is right |
| **One branch at a time** | Enable only attention, then only the FFN | Which stream the second norm reads |
| **Prefix invariance** | Two sequences that share the first $r$ tokens and differ afterward: the logits at positions $<r$ match | The mask is correct and nothing mixes positions outside attention |
| **Batch independence** | Perturb sequence 1 and check that sequence 0's logits do not change | No reduction runs over the batch axis |
| **Edge sizes** | $B=1$, $T=1$, and $T=$ `context_length` | No accidental `squeeze`; the RoPE table bounds are right |
| **Parameter count** | Sum `p.numel()` over `parameters()` and compare to the formula in [[10 Resource accounting]] | Every block is registered and nothing is shared by accident |
| **Gradient smoke test** | Backpropagate `logits.sum()` and check every parameter's `.grad` is finite and present | The autograd graph is intact |
| **Returns logits** | Rows do **not** sum to 1 | You did not apply softmax by mistake |

**Why prefix invariance follows from the design.** Embedding, RMSNorm, SwiGLU, the residual adds, and the LM head all act on one position at a time. Attention reads only keys $j\le i$. By induction over the layers, the representation at position $i$ depends only on tokens $0..i$.

## 5. What the logits are for (preview of §4)

Logit row $i$ scores every vocabulary item as the next token after prefix $0..i$. Cross-entropy (§4.1) compares row $i$ with target $x_{i+1}$ using a stable log-softmax. At generation time, only the last row is used ([[01 The language modeling task#2. Training versus generation|training vs generation]]).

## Check yourself

- Write both residual equations in execution order. Which tensor does the second norm read?
- Why `ModuleList` and not a Python list? Why separate block instances rather than `[block] * L`?
- Which constructor argument sizes the RoPE buffers?
- Explain prefix invariance by induction.
- Which tensors grow linearly with $T$, and which grow quadratically?
