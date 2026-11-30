# Attention and RoPE

**Handout §§3.4.3–3.4.5, pp. 22–26** · [[00 Start Here]] · Previous: [[01 Tensors and model primitives]] · Next: [[03 The decoder and language model]]

## 1. Attention is a weighted read

A **query** describes what a position is looking for, a **key** describes how a position can be matched, and a **value** carries the features that can be retrieved. These are learned projections of hidden states. In self-attention the same sequence provides all three.

For query $q_i$, compare it with every key $k_j$ by taking dot products. Turn those scores into one distribution across eligible keys, then sum their values using that distribution:

$$s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}},\qquad p_{ij}=\operatorname{softmax}_{j}(s_{ij}),\qquad
o_i=\sum_j p_{ij}v_j.$$

Under the simplifying assumption of independent zero-mean unit-variance coordinates, a dot product adds $d_k$ terms of variance 1 and has standard deviation $\sqrt{d_k}$. Scaling keeps the scores on a similar scale as head width changes. Without it, wide heads can start with highly concentrated probabilities and weak softmax gradients. The dot product, softmax, and weighted sum together let the read depend on the actual sequence.

## 2. Stable softmax

Softmax turns each slice along the selected axis into a probability distribution. Adding a common constant to the slice multiplies numerator and denominator by the same factor, which cancels. Subtracting the maximum gives the largest shifted logit value 0, so the largest exponential is 1.

$$p_j=\frac{\exp(s_j-m)}{\sum_r \exp(s_r-m)},\qquad m=\max_r s_r.$$

Keep the reduced axis as a singleton for both max and sum. With generic softmax the caller chooses the axis. With attention the selected axis is the last one, corresponding to keys. If all positions in a row are masked, the formula with $-\infty$ scores gives an undefined result. The causal mask always keeps at least the diagonal. Treat behavior for all-masked rows as a separate interface decision if you later need it.

**Paper check.** `[1000,1001,1002]` becomes `[-2,-1,0]` before exponentiation. The probabilities are about `[0.090,0.245,0.665]`. Adding 50 to all three original entries gives the same answer.

## 3. Scaled dot-product attention and masking

| Tensor | Shape | Meaning |
| --- | --- | --- |
| $Q$ | `[...,T_q,d_k]` | One feature vector per query |
| $K$ | `[...,T_k,d_k]` | One feature vector per key |
| $V$ | `[...,T_k,d_v]` | One payload per key |
| $S=QK^\top/\sqrt{d_k}$ | `[...,T_q,T_k]` | Score for each query–key pair |
| $P$ | `[...,T_q,T_k]` | Each query row sums to 1 |
| $O=PV$ | `[...,T_q,d_v]` | Weighted payload per query |

Here $V$ denotes the values tensor. The vocabulary size $V$ in the rest of the guide is a separate quantity. The handout's self-attention inputs use $T_q=T_k=T$. The table shows why the primitive can also be understood for different query and key lengths. Transpose only the final two key axes. Preserve the leading axes so the same computation can run separately per example and per head.

The assignment's boolean convention is **True means visible**. Replace blocked pre-softmax scores with $-\infty$, which exponentiates to zero, so only visible keys share the probability mass. Applying a zero mask after softmax without renormalizing would leave the visible probabilities summing to less than 1.

For four positions, with rows as queries and columns as keys:

```text
       key 0  1  2  3
query 0    ✓  ·  ·  ·
query 1    ✓  ✓  ·  ·
query 2    ✓  ✓  ✓  ·
query 3    ✓  ✓  ✓  ✓
```

**Paper check.** If three scores in a row are equal and the mask is `[True, True, False]`, the result is the arithmetic mean of the first two values. If only one key is allowed, the result is exactly its value, independent of the raw scores.

## 4. Why RoPE uses rotations

The same hidden vector should be able to interact differently with a token immediately before it and one far back in the prefix. RoPE changes the geometry of query and key vectors so their similarity depends on relative position. The handout pairs **adjacent** features. For head width $K$ and zero-based pair index $r=0,\ldots,K/2-1$, use angle

$$\phi(p,r)=p\,\Theta^{-2r/K}.$$

Pair 0 advances by one radian per position. Subsequent pairs use slower frequencies for $\Theta>1$. In each plane, rotate $(a,b)$ to

$$(a\cos\phi-b\sin\phi,\ a\sin\phi+b\cos\phi).$$

Rotations preserve vector length. Applying two rotations before a dot product gives

$$(R_iq)^\top(R_jk)=q^\top R_i^\top R_jk=q^\top R_{j-i}k.$$

The identity follows because a rotation's transpose is its inverse, and composing rotations in the same plane adds their angles. A shared offset to both positions cancels in the dot product. This property describes the rotary transform itself. The vectors and context produced by a whole model can still depend on the input and causal history.

**Implementation contract to understand.** The last two dimensions are `[T,K]`, with any number of leading batch dimensions. $K$ must be even. Look up cosine and sine using the provided integer positions rather than assuming positions always start at zero. The reusable tables can each have shape `[C,K/2]`, where $C$ is maximum sequence length. One shared table can serve all heads and blocks with the same configuration. Apply the rotation to $Q$ and $K$ only. Values already represent the payload that the rotated similarities select.

**Paper checks.**

- Position 0 leaves every vector unchanged.
- At angle $\pi/2$, $(1,0)$ rotates to $(0,1)$.
- With $K=4$, the pairs are features $(0,1)$ and $(2,3)$.
- Compare the same query and key at positions $(2,5)$ and $(4,7)$. The rotated dot products agree up to rounding.

## 5. Multi-head attention

A projection produces $D$ features per token. Split those features into $H$ contiguous groups of width $K=D/H$. Each head gets a different learned slice from each of the $Q$, $K$, and $V$ projections. A head is an independent attention calculation with its own probability distribution across keys. The output projection mixes information across the concatenated heads.

```text
X                               [B,T,D]
Q, K, V after three projections [B,T,D] each
Split width into heads          [B,T,H,K] each
Move heads before positions     [B,H,T,K] each
Apply RoPE to Q and K           [B,H,T,K] each
Scores and probabilities        [B,H,T,T]
Weighted values                 [B,H,T,K]
Restore position-first order    [B,T,H,K]
Concatenate head features       [B,T,D]
Project head outputs            [B,T,D]
```

Apply the same rotation to every head for a given token position. For per-example positions `[B,T]`, a singleton head axis makes the looked-up factors broadcast with `[B,H,T,K/2]`. Shared positions `[T]` naturally broadcast across both batch and heads.

**Paper check.** With $B=2$, $T=3$, $D=8$, and $H=2$, each head has width 4. A score tensor has shape `[2,2,3,3]`, one $3\times 3$ matrix per example and head. The position-0 head output equals its own projected value because only key 0 is allowed. At the full attention module output, that value has also passed through the head concatenation and output projection.
