# 08 · Causal multi-head self-attention

**Handout §3.4.5, pp. 25–26** · [[00 Start Here]] · Previous: [[07 Softmax and scaled dot-product attention]] · Next: [[09 Transformer block and full LM]]

## 1. Definition: eqs. (12)–(14)

$$\operatorname{MultiHead}(Q,K,V)=\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\tag{12}$$
$$\text{head}_i=\operatorname{Attention}(Q_i,K_i,V_i)\tag{13}$$
$$\operatorname{MultiHeadSelfAttention}(x)=W_O\,\operatorname{MultiHead}(W_Qx,\ W_Kx,\ W_Vx)\tag{14}$$

$Q_i$, $K_i$, and $V_i$ are **slice $i$** of size $d_k$ or $d_v$ along the feature dimension of the projected $Q$, $K$, and $V$. The learnable parameters are:

| Weight | Shape | Role |
| --- | --- | --- |
| $W_Q$ | $hd_k\times d_{model}$ | Query projection for all heads together |
| $W_K$ | $hd_k\times d_{model}$ | Key projection |
| $W_V$ | $hd_v\times d_{model}$ | Value projection |
| $W_O$ | $d_{model}\times hd_v$ | Output projection, which mixes the heads |

Following Vaswani et al., **$d_k=d_v=d_{model}/h$**, so every matrix is $D\times D$. Each of $W_Q$, $W_K$, and $W_V$ can be read as $h$ separate per-head matrices stacked along the **output** dimension. Head $i$ owns rows $[i\,d_k,\ (i+1)\,d_k)$. That is why **one** matmul per projection computes every head at once, giving **three matmuls total** for Q, K, and V.

Footnote 5 adds a stretch goal: fuse $W_Q$, $W_K$, and $W_V$ into one $3D\times D$ weight, so a single matmul produces all three. Get the separate version passing first. Check `tests/adapters.py` to see how the Q, K, and V weights are passed to you.

## 2. Why multiple heads?

One attention head produces **one** distribution over keys per query, so it can only "look" one way at a time. With $h$ heads, each query can simultaneously attend:

- to the previous token in one head
- to the subject of the sentence in another head
- to matching brackets in a third head, and so on

Each head works in its own $d_k$-dimensional subspace. $W_O$ then **mixes** the concatenated head outputs back into the residual stream. The total cost is about the same as one head of width $D$, because the work is split, not multiplied.

## 3. The data flow, with shapes

```text
x                                   [B, T, D]
Q = x W_Qᵀ, K = x W_Kᵀ, V = x W_Vᵀ   [B, T, D] each        (3 matmuls, your Linear)
split D → (H, d_k)                  [B, T, H, d_k]
move heads forward                  [B, H, T, d_k]         (heads become a batch dim)
RoPE on Q and K (not V)             [B, H, T, d_k]
scores Q Kᵀ / √d_k                  [B, H, T, T]
causal mask, softmax over keys      [B, H, T, T]
weights × V                         [B, H, T, d_k]
move heads back                     [B, T, H, d_k]
merge (H, d_k) → D                  [B, T, D]              (= Concat of heads)
output projection W_O               [B, T, D]
```

With einops the split is `"b t (h d) -> b h t d"` and the merge is `"b h t d -> b t (h d)"`. Pass `h=num_heads` when splitting. The `(h d)` order makes head $i$ the $i$-th contiguous block of features, which matches the row slicing of $W_Q$ described above.

> [!warning] Merge pitfall
> Calling `reshape(B, T, D)` directly on a `[B, H, T, d]` tensor produces the right shape with scrambled values. Move $H$ back next to $d$ first. See [[02 Batching einsum and notation#4. Reshape versus transpose (pitfall)|reshape vs transpose]].

## 4. Causal masking

**Goal.** When the model predicts token $i+1$ from $t_1..t_i$, it must not see $t_{i+1}..t_n$, for two reasons:

1. At inference those tokens do not exist yet.
2. During training they would **leak the answer**. The model could copy its target and learn nothing.

**The naive approach** runs MHA $n$ times, once on each prefix. That is correct and far too slow.

**The real approach** runs MHA once, with a mask that lets query $i$ see keys $j\le i$:

```text
         key 0  1  2  3
query 0      ✓  ·  ·  ·
query 1      ✓  ✓  ·  ·
query 2      ✓  ✓  ✓  ·
query 3      ✓  ✓  ✓  ✓
```

The mask is lower-triangular with the diagonal included, and under the **True = attend** convention it is $M_{ij}=(j\le i)$. Ways to build it:

- with `torch.triu`, then invert it, because `triu` marks the *future* upper triangle (use `diagonal=1`)
- equivalently with `torch.tril` of ones
- with a **broadcasted index comparison**: positions as a column `[T, 1]` compared to positions as a row `[1, T]`, giving query position ≥ key position

Pass it to your SDPA from [[07 Softmax and scaled dot-product attention]], which already supports masks. Create it on the same device as $x$. The diagonal is always True, so no row is fully masked and no NaNs appear.

**Masking happens inside every attention layer.** Every attention layer uses the same causal mask, so no position anywhere in the network ever reads a future position. All other operations act position-wise. Together these give **prefix invariance** for the whole LM, which [[09 Transformer block and full LM]] shows how to test.

## 5. Applying RoPE inside MHA

- Rotate **Q and K, not V** (see [[06 RoPE#6. Where RoPE is applied|where RoPE is applied]]).
- **Treat heads as a batch dimension.** Apply exactly the same rotation to every head's $q$ and $k$ at a given position. The RoPE module sees $d_k$ = the **per-head** width.
- Apply RoPE **after** the head split, so pairs never cross head boundaries, and **before** $QK^\top$.
- **Token positions:** if none are given, use `arange(T)`. Broadcast `[T]` over batch and heads, or reshape `[B, T]` to `[B, 1, T]` for the head axis.
- The starter may have separate adapters and tests for MHA with and without RoPE, for example a `..._with_rope` variant. Check `tests/adapters.py` for `theta`, `max_seq_len`, and `token_positions` arguments. Note that `-k test_multihead_self_attention` also matches any test whose name contains that string.

## 6. Problem (`multihead_self_attention`) · 5 points

- **Deliverable:** causal MHA as an `nn.Module`, accepting at least:
  - `d_model: int`, the width of the block input
  - `num_heads: int`, the number of heads
  - and, with RoPE, `theta` and `max_seq_len` (or a shared RoPE module), plus optional `token_positions` in `forward`
- $d_k=d_v=d_{model}/h$. Assert `d_model % num_heads == 0`, and that $d_k$ is even when RoPE is used.
- Use your own `Linear` for $W_Q$, $W_K$, $W_V$, and $W_O$, with no bias. Use your own SDPA and softmax, and do **not** use `F.scaled_dot_product_attention` or `nn.MultiheadAttention`.
- **Test:** `adapters.run_multihead_self_attention` → `uv run pytest -k test_multihead_self_attention`.

## 7. Paper checks

- **Ledger:** $B=2$, $T=3$, $D=8$, $H=2$ gives $d_k=4$. Q, K, and V by head have shape `[2,2,3,4]`, and the scores have shape `[2,2,3,3]`, one $3\times3$ matrix per (example, head).
- **$T=1$:** softmax over one key gives 1, so the output equals $W_O(\text{value})$, i.e. the value path followed by the output projection.
- **Position 0** of any sequence attends only to itself.
- **Causality:** change the **last** token. Outputs at positions $0..T-2$ must not change, bit for bit up to floating-point noise.
- **Head bookkeeping:** feed a numbered tensor (`arange`) through split and merge with no attention in between. You should get the input back exactly.

## Check yourself

- Why does one $D\times D$ matmul compute Q for every head?
- Draw the causal mask for $T=4$ and give the inequality it encodes.
- Why do the heads see the same RoPE rotation?
- What symptom does a wrong merge produce, and what symptom does a wrong mask orientation produce?
- What does $W_O$ do that concatenation alone does not?
