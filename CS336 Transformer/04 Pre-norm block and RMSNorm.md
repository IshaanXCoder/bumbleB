# 04 · Pre-norm block and RMSNorm

**Handout §3.4 intro and §3.4.1, pp. 19–20** · [[00 Start Here]] · Previous: [[03 Initialization Linear and Embedding]] · Next: [[05 SwiGLU feed-forward]]

## 1. Two sublayers per block

Each block has two sublayers (Vaswani et al., 2017, §3.1):

1. **Multi-head self-attention.** This is the only place where positions mix.
2. **Position-wise feed-forward network.** It acts on each position independently.

Each sublayer is wrapped in a **residual connection**, so its output is *added* to its input.

## 2. Post-norm versus pre-norm

| | Post-norm (original Transformer) | Pre-norm (this assignment, GPT-3, LLaMA, PaLM) |
| --- | --- | --- |
| Equation | $y = \operatorname{Norm}(x + \operatorname{Sublayer}(x))$ | $y = x + \operatorname{Sublayer}(\operatorname{Norm}(x))$ |
| Where the norm sits | On the **output**, after the residual add | On the **input** to each sublayer |
| Extra norm | None | **One final norm** after the last block |
| Residual path | Normalized at every layer | **Clean**: embeddings to output with no normalization in the way |
| Training | Needs learning-rate warmup and careful tuning, and can diverge when deep | More stable (Nguyen & Salazar 2019; Xiong et al. 2020) |

**The "residual stream" intuition.** In a pre-norm model, the hidden state $x$ flows unchanged from the embedding to the final norm. Each sublayer *reads* a normalized copy of it and *writes* an additive update into it:

$$x_{\ell+1} = x_\ell + f_\ell(\operatorname{Norm}(x_\ell)).$$

**Why this helps gradients.** Differentiate the update:

$$\frac{\partial x_{\ell+1}}{\partial x_\ell}=I+\frac{\partial f_\ell}{\partial x_\ell}.$$

The identity term gives every layer a direct gradient path from the loss, with no product of many Jacobians that could vanish or explode. In post-norm, the norm Jacobian sits on that path at every layer.

**Why the final norm is needed.** Updates accumulate, so the size of the residual stream drifts with depth. In post-norm, the last operation was already a norm. In pre-norm it was not, so you add one before the LM head.

**Consequence for testing.** If every sublayer's output projection is zero, every block becomes the **identity**. That gives a useful unit test in [[09 Transformer block and full LM]].

## 3. RMSNorm (§3.4.1) · 1 point

Following LLaMA (Touvron et al.), the model uses RMSNorm (Zhang & Sennrich, eq. 4) instead of LayerNorm (Ba et al., 2016). For one position's activation vector $a\in\mathbb R^{d_{model}}$:

$$\operatorname{RMSNorm}(a_i)=\frac{a_i}{\operatorname{RMS}(a)}\,g_i,\qquad \operatorname{RMS}(a)=\sqrt{\frac{1}{d_{model}}\sum_{i=1}^{d_{model}}a_i^2+\varepsilon}.$$

- $g\in\mathbb R^{d_{model}}$ is a learnable **gain**. There are `d_model` gain parameters, initialized to ones.
- $\varepsilon$ is a hyperparameter, usually $10^{-5}$. It sits **inside** the square root, added to the mean square. Do not add it outside the root.

### What each piece does

- **Squaring** measures magnitude regardless of sign. Taking the **mean**, not the sum, makes the result independent of $D$. The **square root** brings it back to the units of $a$.
- **The whole vector shares one denominator.** Each feature then gets its own gain $g_i$, so the network can learn to emphasize or suppress specific features after normalization.
- **There is no mean subtraction and no bias.** RMSNorm rescales and never re-centers. Before the gains, the output points in the same direction as $a$; only its length changes.
- **The output is scale-invariant:** $\operatorname{RMSNorm}(c\,a)=\operatorname{RMSNorm}(a)$ for $c>0$, ignoring $\varepsilon$. A token's representation can grow large in the residual stream without blowing up the sublayers that read it.
- **$\varepsilon$** keeps the operation finite for an all-zero vector, whose output is zero rather than NaN, and limits amplification for tiny vectors.
- **The reduction is over the feature axis (the last one) only.** Each position and each batch element is normalized independently. There is no sharing across tokens or the batch, unlike BatchNorm.

### RMSNorm versus LayerNorm

| | LayerNorm | RMSNorm |
| --- | --- | --- |
| Formula | $\dfrac{a-\mu}{\sqrt{\sigma^2+\varepsilon}}\odot g + b$ | $\dfrac{a}{\sqrt{\overline{a^2}+\varepsilon}}\odot g$ |
| Statistics | Mean and variance | Mean square only |
| Learned parameters | Gain and bias, $2D$ | Gain only, $D$ |
| Cost | Two reductions | One reduction |

Empirically, RMSNorm matches LayerNorm quality. It is cheaper and simpler, which is why LLaMA-family models use it.

### Upcasting pattern (required)

The handout specifies this structure for `forward`:

```python
in_dtype = x.dtype
x = x.to(torch.float32)
# Your code here performing RMSNorm
...
result = ...
# Return the result in the original dtype
return result.to(in_dtype)
```

**Why.** `float16` has a maximum value of 65504. An activation of 300 squares to 90000, which overflows to `inf`. The output would then be 0 or NaN. `bfloat16` has the range but little precision, so a sum of many squares loses accuracy. Doing the reduction in float32 and casting back gives correct statistics and keeps the caller's dtype.

### Interface

- `__init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None)`
  - `d_model` is the hidden dimension.
  - `eps` is the numerical-stability epsilon.
  - `device` and `dtype` apply to the gain parameter.
- `forward(self, x: torch.Tensor) -> torch.Tensor` takes `(batch_size, sequence_length, d_model)`, or more generally `(..., d_model)`, and returns the same shape.

**Test.** Implement `adapters.run_rmsnorm` and run `uv run pytest -k test_rmsnorm`.

### Implementation shape notes

- Reduce over `dim=-1` with **`keepdim=True`**. The denominator then has shape `(..., 1)` and broadcasts against `(..., D)`. Without `keepdim`, `(B, T)` will not broadcast against `(B, T, D)`, or worse, it broadcasts along the wrong axis when $T = D$.
- The gain `(D,)` broadcasts from the right automatically.
- `torch.rsqrt` (reciprocal square root) is allowed and avoids a division.

### Paper checks

- With $a=[3,4]$, $g=[1,1]$, and $\varepsilon\approx0$, the mean square is $(9+16)/2=12.5$ and $\operatorname{RMS}=\sqrt{12.5}\approx3.536$. The output is $\approx[0.849, 1.131]$, and its own RMS is 1.
- Scale invariance: $[30, 40]$ gives the same output.
- With $g=[2, 0.5]$, the output becomes $\approx[1.697, 0.566]$, so each feature has its own gain.
- Two tokens in one batch, $[3,4]$ and $[0.3, 0.4]$, normalize to the same vector. Each uses its **own** denominator.
- The zero vector gives $0/\sqrt{\varepsilon}=0$. The output is finite and zero.

## Check yourself

- Write the pre-norm and post-norm sublayer equations from memory.
- Why does pre-norm need a final norm and post-norm does not?
- Which axis does RMSNorm reduce over, and what is the denominator's shape?
- Why must $\varepsilon$ go inside the square root to match the reference?
- What breaks in float16 without upcasting?
