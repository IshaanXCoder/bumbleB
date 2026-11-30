# 07 · Softmax and scaled dot-product attention

**Handout §3.4.4, pp. 23–25** · [[00 Start Here]] · Previous: [[06 RoPE]] · Next: [[08 Causal multi-head self-attention]]

## 1. Softmax, eq. (10)

$$\operatorname{softmax}(v)_i=\frac{\exp(v_i)}{\sum_{j=1}^{n}\exp(v_j)}$$

Softmax turns arbitrary real scores into a probability distribution: every output is positive and they sum to 1. It preserves order, so a bigger score gives a bigger probability. It is a smooth version of argmax. Scaling the scores up makes it sharper, and scaling them down makes it more uniform.

### The overflow problem and its fix

`exp(v)` overflows to `inf` once $v$ is above about 88.7 in float32, and around 11 in float16. The result is then $\infty/\infty=$ **NaN**.

Softmax is **invariant to adding a constant $c$** to every input:

$$\frac{e^{v_i+c}}{\sum_j e^{v_j+c}}=\frac{e^{c}e^{v_i}}{e^{c}\sum_j e^{v_j}}=\operatorname{softmax}(v)_i.$$

Choose $c=-\max_j v_j$. The largest shifted entry is then 0, so the largest exponential is exactly 1. Nothing can overflow, and the denominator is at least 1, so you never divide by zero. Very negative entries underflow to 0, which is harmless.

### Problem (`softmax`) · 1 point

- **Deliverable:** a function taking `(tensor, dim)` that applies softmax along dimension `dim`. The output has the same shape as the input, and every slice along `dim` sums to 1.
- **Must use the subtract-max trick** along that dimension.
- **Implementation notes:**
  - Take the max along `dim` with `keepdim=True`. Note that `torch.max(x, dim)` returns a `(values, indices)` pair, and `amax` does not.
  - Sum along the same `dim`, also with `keepdim=True`.
  - The function must work for any `dim`, not only the last one.
- **Test:** `adapters.run_softmax` → `uv run pytest -k test_softmax_matches_pytorch`.

**Paper check.** $[1000,1001,1002]$ shifts to $[-2,-1,0]$, giving $\approx[0.090,0.245,0.665]$. Adding 50 to every entry gives the same answer. Without the shift, $e^{1000}$ overflows in float32 and every output becomes NaN.

## 2. Scaled dot-product attention, eq. (11)

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,\qquad Q\in\mathbb R^{n\times d_k},\ K\in\mathbb R^{m\times d_k},\ V\in\mathbb R^{m\times d_v}.$$

$Q$, $K$, and $V$ are **inputs** to this function, not learned parameters. The learned projections live in MHA ([[08 Causal multi-head self-attention]]).

### Intuition: a soft dictionary lookup

- A **query** $q_i$ says what position $i$ is looking for.
- A **key** $k_j$ says what position $j$ offers for matching.
- A **value** $v_j$ is the content that position $j$ hands over when it is matched.
- **Score** $s_{ij}=q_i\cdot k_j/\sqrt{d_k}$ measures how well query $i$ matches key $j$.
- **Weights** $p_{ij}=\operatorname{softmax}_j(s_{ij})$ turn each query's scores into a distribution over the keys.
- **Output** $o_i=\sum_j p_{ij}v_j$ is a weighted average of the values. Its shape is $d_v$, independent of $m$.

A hard dictionary would return the single value whose key matches exactly. Attention returns a **differentiable blend** of values, weighted by similarity. This is the operation that lets information move between positions.

### Why divide by $\sqrt{d_k}$?

Assume the entries of $q$ and $k$ are independent with mean 0 and variance 1. Then

$$\operatorname{Var}(q\cdot k)=\sum_{t=1}^{d_k}\operatorname{Var}(q_tk_t)=d_k,$$

so the standard deviation is $\sqrt{d_k}$. With $d_k=128$, raw scores have a standard deviation of about 11. Softmax over scores that large is nearly one-hot, and its gradients are almost zero: $\partial p_i/\partial s_j = p_i(\delta_{ij}-p_j)\approx0$ when one $p$ is close to 1. Dividing by $\sqrt{d_k}$ brings the scores back to unit variance for every head width.

### Shapes

| Tensor | Shape | Meaning |
| --- | --- | --- |
| $Q$ | `(batch, ..., n, d_k)` | One query per query position |
| $K$ | `(batch, ..., m, d_k)` | One key per key position |
| $V$ | `(batch, ..., m, d_v)` | One value per key position |
| $S=QK^\top/\sqrt{d_k}$ | `(batch, ..., n, m)` | Rows are queries, columns are keys |
| $P=\operatorname{softmax}(S)$ along the **last** axis (keys) | `(batch, ..., n, m)` | Each row sums to 1 |
| $O=PV$ | `(batch, ..., n, d_v)` | One blended value per query |

- Transpose **only the last two axes** of $K$. Use `K.transpose(-2, -1)`, or einsum `"... q d, ... k d -> ... q k"`. Never use `.T` on a tensor with more than 2 dimensions: it reverses all the axes.
- Softmax runs over the **key** axis (the last one), because each query distributes its attention across keys.
- In self-attention $n=m=T$. Keeping $n\ne m$ in mind helps you catch bugs, so test with $n\ne m$ and $d_v\ne d_k$.

## 3. Masking

The mask $M\in\{\text{True},\text{False}\}^{n\times m}$ uses the convention **True = may attend**, meaning information flows from key $j$ to query $i$. The handout calls this "slightly confusing", because some libraries use the opposite convention. For example, the mask `[[True, True, False]]` means the single query attends only to the first two keys.

**How masking works.** Set masked pre-softmax scores to $-\infty$, which is equivalent to adding $-\infty$ where the mask is False. Then $e^{-\infty}=0$, so masked keys get exactly zero probability, and softmax renormalizes over the allowed keys. The allowed probabilities then **sum to 1**, as the deliverable requires.

**Why not mask after softmax?** Zeroing probabilities after softmax leaves rows that sum to less than 1, so the visible keys' weights would be wrong unless you renormalized.

**Why mask at all, rather than slicing?** Running attention separately on every subsequence is far slower than one batched matmul with a mask.

**Implementation options:** `scores.masked_fill(~mask, float('-inf'))` or `torch.where(mask, scores, -inf)`. The mask has shape `(seq_len, seq_len)`, or more generally `(n, m)`, and broadcasts over the leading dimensions. Make sure it is on the same device as the scores.

**Fully masked rows.** If an entire row is False, all its scores are $-\infty$. Then the max is $-\infty$, $-\infty-(-\infty)$ is NaN, and the output is NaN. A causal mask always keeps the diagonal, so this never happens here. Padding masks in later assignments would need care.

### Problem (`scaled_dot_product_attention`) · 5 points

- **Deliverable:** keys and queries of shape `(batch_size, ..., seq_len, d_k)` and values of shape `(batch_size, ..., seq_len, d_v)`, where `...` is any number of extra batch-like dimensions. The output has shape `(batch_size, ..., seq_len, d_v)`.
- An **optional boolean mask** of shape `(seq_len, seq_len)`. Probabilities where the mask is True sum to 1, and probabilities where it is False are 0.
- Use **your own softmax** from above.
- **Tests:** `adapters.run_scaled_dot_product_attention`.
  - `uv run pytest -k test_scaled_dot_product_attention` checks 3-D inputs.
  - `uv run pytest -k test_4d_scaled_dot_product_attention` checks 4-D inputs (an extra head axis).

## 4. Paper checks

- **Equal scores, two keys:** the output is the mean of $v_1$ and $v_2$.
- **Three equal scores with mask `[True, True, False]`:** the output is $\frac12(v_1+v_2)$. The third value has no influence at all.
- **Only one key allowed:** the output is exactly that key's value, whatever the scores are. This is why causal position 0 outputs its own value.
- **Strongly peaked scores**, e.g. $[10, 0]$ with $d_k=1$: the weights are about $[0.99995,\ 0.00005]$, so the output is about $v_1$.
- **Batch-like axes:** a 4-D call with shape `[B, H, T, d]` should equal stacking $H$ separate 3-D calls.

## 5. Cost

| Product | Shapes | FLOPs, per head and per sequence |
| --- | --- | --- |
| $QK^\top$ | `[n, d_k] × [d_k, m]` | $2nmd_k$ |
| $PV$ | `[n, m] × [m, d_v]` | $2nmd_v$ |

For self-attention with $n=m=T$, the cost is **quadratic in $T$**. The score matrix also takes $O(T^2)$ memory per head. That quadratic growth drives part (e) of the accounting problem ([[10 Resource accounting]]).

## Check yourself

- Prove that softmax is shift-invariant, and explain why subtracting the max avoids both overflow and division by zero.
- Which axis does attention's softmax run over? Why that one?
- Derive the $\sqrt{d_k}$ scaling.
- With True meaning "attend", where do you put $-\infty$?
- Why does masking after softmax give wrong answers?
