# 05 · SwiGLU feed-forward network

**Handout §3.4.2, pp. 21–22** · [[00 Start Here]] · Previous: [[04 Pre-norm block and RMSNorm]] · Next: [[06 RoPE]]

## 1. Role in the block

Attention moves information **between** positions. The feed-forward network, or FFN, then processes **each position on its own** with the same weights. It is "position-wise". If you permute the positions of the input, the output is permuted in the same way.

The FFN holds about two-thirds of each block's parameters. It is often described as the model's key–value memory: the first projection detects patterns, and the second writes the associated features back to the residual stream.

## 2. From the original FFN to SwiGLU

**Original Transformer (Vaswani et al., §3.3):** two linear layers with a ReLU between them, and inner width $d_{ff}=4\,d_{model}$:

$$\operatorname{FFN}_{\text{ReLU}}(x)=W_2\,\operatorname{ReLU}(W_1x),\qquad \operatorname{ReLU}(x)=\max(0,x).$$

**Modern LLMs make two changes.** Llama 3, Qwen 2.5, and others use a different activation, **SiLU**, and add a **gate** (GLU). Following PaLM and LLaMA, they also drop the biases.

### SiLU (Swish), eq. (5)

$$\operatorname{SiLU}(x)=x\cdot\sigma(x)=\frac{x}{1+e^{-x}}$$

![SiLU vs ReLU (handout Figure 3)](assets/handout-silu-vs-relu.png)

| Property | ReLU | SiLU |
| --- | --- | --- |
| Smooth at 0 | No (kink) | **Yes** |
| Negative outputs | Never | Small negative dip, minimum ≈ −0.278 at $x\approx-1.278$ |
| Large positive $x$ | $x$ | ≈ $x$ |
| Large negative $x$ | 0 | → 0 from below |
| Gradient for $x<0$ | 0, so units can "die" | Nonzero near 0 |
| Value at 0 | 0 | 0, with slope 0.5 |

Some values: $\operatorname{SiLU}(-1)\approx-0.269$, $\operatorname{SiLU}(1)\approx0.731$, $\operatorname{SiLU}(2)\approx1.762$, $\operatorname{SiLU}(-5)\approx-0.034$. The derivative is $\sigma(x)\bigl(1+x(1-\sigma(x))\bigr)$.

### GLU (Dauphin et al.), eq. (6)

$$\operatorname{GLU}(x,W_1,W_2)=\sigma(W_1x)\odot W_2x$$

Here $\odot$ is elementwise multiplication. One projection decides **how much** of each feature passes, through a gate in $(0,1)$. The other projection supplies **what** passes. According to Dauphin et al., gates "reduce the vanishing gradient problem for deep architectures by providing a linear path for the gradients while retaining non-linear capabilities". The $W_2x$ branch is linear in $x$, so the gradient flows through it scaled by the gate.

### SwiGLU, eq. (7)

Replace the sigmoid gate with SiLU, then project back down:

$$\boxed{\operatorname{FFN}(x)=\operatorname{SwiGLU}(x,W_1,W_2,W_3)=W_2\bigl(\operatorname{SiLU}(W_1x)\odot W_3x\bigr)}$$

$$x\in\mathbb R^{d_{model}},\qquad W_1,W_3\in\mathbb R^{d_{ff}\times d_{model}},\qquad W_2\in\mathbb R^{d_{model}\times d_{ff}}.$$

| Step | Weight (stored as `d_out × d_in`) | Output shape |
| --- | --- | --- |
| Gate preactivation $W_1x$ | $W_1$: `[F, D]` | `[B, T, F]` |
| Value branch $W_3x$ | $W_3$: `[F, D]` | `[B, T, F]` |
| $\operatorname{SiLU}(\text{gate})\odot\text{value}$ | none | `[B, T, F]` |
| Down projection $W_2(\cdot)$ | $W_2$: `[D, F]` | `[B, T, D]` |

> [!warning] Naming trap
> $W_2$ is the **down** projection. $W_1$ (gate, **gets SiLU**) and $W_3$ (value, **no activation**) are the two up projections. The numbering does not follow execution order. Match the adapter's `w1`, `w2`, and `w3` to these roles exactly.

Shazeer (2020) proposed SwiGLU and showed it beats ReLU and plain SiLU FFNs on language modeling. Later in this assignment you will run your own SwiGLU versus SiLU ablation. The handout quotes the paper: *"We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."* The moral is to keep an empirical mindset.

## 3. Choosing $d_{ff}$: the 8/3 rule

A ReLU FFN with $d_{ff}=4D$ has $2\cdot D\cdot 4D=8D^2$ weights. SwiGLU has **three** matrices, so its parameter count is $3DF$. Setting $3DF=8D^2$ gives

$$d_{ff}=\tfrac{8}{3}\,d_{model}.$$

This keeps the parameter count, and also the FLOPs, comparable. Then **round to a multiple of 64**, so that matrix shapes map cleanly onto GPU tiles and tensor cores.

**Rounding rule example.** The handout's XL value comes from $\frac{8}{3}\cdot1600=4266.\overline{6}$. Since $4266.\overline6/64\approx66.67$, it rounds to $67\cdot64=4288$.

> [!important] When a value is supplied, use it
> The constructor takes `d_ff` as an argument. Tests, adapters, and configs pass an explicit `d_ff`, and you must use **exactly** that value. Apply the 8/3 rule only when **you** pick the configuration, for example in training experiments.

## 4. Problem (`positionwise_feedforward`) · 2 points

- **Deliverable:** a SwiGLU feed-forward network built from a SiLU activation and a GLU.
- **Note:** you **may use `torch.sigmoid`** here, for numerical stability. You still must not use `F.silu`.
- Set $d_{ff}\approx\frac83 d_{model}$, rounded to a multiple of 64, when you choose it.
- Build all three projections from **your own `Linear`** with no bias.
- **Test:** implement `adapters.run_swiglu` and run `uv run pytest -k test_swiglu`.

A typical constructor takes `(d_model, d_ff, device=None, dtype=None)`. Check the adapter for the names and shapes of the weights it passes.

## 5. Paper checks

- Suppose the gate preactivation $W_1x=[0, 2]$ and the value branch $W_3x=[7, 3]$. Then $\operatorname{SiLU}([0,2])=[0, 1.762]$ and the product is $\approx[0, 5.285]$. A gate of 0 kills the feature even though its value was 7.
- **Swap the branches by mistake:** $\operatorname{SiLU}([7,3])\odot[0,2]=[0, 5.715]$. The result is different, so asymmetric test values catch the swap.
- If the value branch is all zeros, the output is exactly zero, because there are no biases.
- Position-wise check: permute the $T$ axis of the input and the output should be permuted identically.

## 6. Cost summary

| Quantity | Formula |
| --- | --- |
| Parameters | $3DF$, about $8D^2$ when $F\approx\frac83 D$ |
| Forward matmul FLOPs, one sequence | $2TDF\times3 = 6TDF$ |
| Activation memory | Two `[B, T, F]` intermediates plus their product |

## Check yourself

- Which matrix gets the SiLU? Which one maps back to $D$?
- Derive $d_{ff}=\frac83 d_{model}$ from parameter matching.
- Why is SiLU's small negative region useful compared to ReLU?
- Why is the FFN called position-wise, and what test checks it?
