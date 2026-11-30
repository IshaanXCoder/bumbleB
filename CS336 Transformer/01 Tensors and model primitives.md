# Tensors and model primitives

**Handout §§3.2–3.4.2, pp. 14–22** · [[00 Start Here]] · Next: [[02 Attention and RoPE]]

## 1. Read a tensor by naming its axes

| Symbol | Meaning |
| --- | --- |
| $B$ | Number of independent sequences in a batch |
| $T$ | Number of positions in each input sequence |
| $D$ | Model width, also called `d_model` |
| $F$ | Inner feed-forward width, also called `d_ff` |
| $H$ | Number of attention heads |
| $K$ | Per-head width in this model, $D/H$ |
| $V$ | Vocabulary size |
| $L$ | Number of decoder blocks |
| $C$ | Configured maximum context length |

A hidden state of shape `[B,T,D]` is $BT$ vectors of length $D$. Each token position can carry many features at once. Two vectors can be processed with the same learned weights and still produce different outputs because the vectors themselves differ.

**Contraction** sums across a shared index. If $x$ ends in an input axis $i$ and $W$ has an output axis $o$ and input axis $i$, the sum over $i$ leaves $o$. With named einsum axes, indices omitted from the output are the ones that get summed. The pattern `...i,oi->...o` leaves every leading input dimension intact.

**Broadcasting** aligns axes from the right. A gain vector `[D]` can scale `[B,T,D]` because the last axes match and the missing leading axes behave like ones. A mask `[T,T]` broadcasts over `[B,H,T,T]` for the same reason. Singleton axes also let you deliberately share data across heads or positions.

**Reshape versus permutation.** Reshaping splits or merges dimensions while preserving the logical element order. Transposing swaps the meanings and strides of axes. After a transpose, a tensor may have noncontiguous storage. Use a reshape operation that can handle a copy when needed, or use a named rearrangement. To check your mental model, trace integers through a reshape and a transpose on a small tensor.

## 2. Parameters, buffers, and activations

A **parameter** is trainable model state. A **buffer** is module state that can follow device moves and may be omitted from serialization if it can be recreated. An **activation** is an intermediate result of a forward pass. For this model, an embedding table is a parameter, precomputed RoPE sinusoids can be buffers, and the embedded token sequence is an activation.

`nn.Module` provides parameter registration, device moves, and state loading. Call the parent constructor before assigning submodules and parameters. Register repeating blocks in a `ModuleList` so their parameters appear in the model state. For official numerical tests, supplied weights replace initialization through the adapter. Check initialization separately from forward-pass agreement.

## 3. Linear · change the feature basis

One output feature is a weighted sum of the input features. Different rows of $W$ learn different combinations.

$$y_o = \sum_i W_{o,i}x_i$$

Store $W$ as `[d_out,d_in]`. For a row-oriented input, multiplication uses $xW^\top$, so `[...,d_in]` becomes `[...,d_out]`. The assignment uses no bias and initializes $W$ with a zero-mean truncated normal with variance $2/(d_{in}+d_{out})$. The initialization API takes standard deviation, the square root of that variance. The truncation bounds are $\pm 3\sigma$.

**Paper check.** For $x=[2,-1]$ and rows $[1,3]$, $[-2,4]$, $[0,5]$, compute all three outputs before reading the answer. They are $[-1,-8,-5]$. Distinct input and output widths help expose orientation errors.

## 4. Embedding · retrieve a learned vector for an ID

An ID identifies a row in a table. Its numerical value gives the row index. Treating IDs as real-valued features would impose accidental relationships between their indices. A lookup is mathematically equivalent to selecting a row with a one-hot vector, but direct indexing avoids constructing the one-hot tensor.

- Store the trainable table as `[V,D]`.
- Integer inputs `[B,T]` select rows and produce `[B,T,D]`.
- The table starts from a standard normal truncated to $[-3,3]$.
- Repeated occurrences of an ID look up the same vector. Their gradient contributions accumulate into the same parameter row.

**Paper check.** Give a table four rows with distinct values and trace IDs `[[2,0],[2,3]]`. Identify the repeated output and the one row that would receive no gradient from this batch.

## 5. RMSNorm · control scale one token at a time

For a single token's $D$ features,

$$s(x)=\sqrt{\frac{1}{D}\sum_{j=1}^{D}x_j^2+\epsilon},\qquad y_j=g_j\frac{x_j}{s(x)}.$$

Squaring removes the sign when measuring magnitude. The square root restores the units of $x$. Each feature shares the same denominator at a given position, then gets its own learned gain $g_j$. There is no mean subtraction, so RMSNorm preserves sign and, before learned gains, direction. The epsilon inside the square root keeps the denominator usable near zero.

Compute in float32 before squaring and return the original input dtype. Keep the feature axis as a singleton on the denominator, giving it shape `[...,1]`. The gain starts as ones and the suggested epsilon is $10^{-5}$.

**Paper check.** With unit gain and negligible epsilon, $[3,4]$ has RMS $\sqrt{12.5}$ and output approximately $[0.849,1.131]$. Its mean square is approximately 1. If two tokens have different magnitudes, each gets its own denominator.

## 6. SwiGLU · conditional feature mixing at one position

The feed-forward sublayer first builds two different sets of $F$ features. One branch supplies a nonlinear gate and the other supplies the values to modulate. A final projection brings the result back to $D$ dimensions for the residual addition.

$$\operatorname{SiLU}(u)=u\,\sigma(u),\qquad
\operatorname{FFN}(x)=W_2\bigl(\operatorname{SiLU}(W_1x)\odot (W_3x)\bigr).$$

| Operation | Weight | Output |
| --- | --- | --- |
| Gate projection | $W_1$ is `[F,D]` | `[B,T,F]` |
| Value projection | $W_3$ is `[F,D]` | `[B,T,F]` |
| SiLU and elementwise product | No extra weights | `[B,T,F]` |
| Down projection | $W_2$ is `[D,F]` | `[B,T,D]` |

SiLU is smooth and can return negative values. Each gated product uses corresponding features, and the last matrix mixes those products. Moving one input token to a different position just moves its feed-forward output with it because the sublayer has no cross-position operation.

A two-projection FFN with width $4D$ has $8D^2$ weights. SwiGLU has three projections, so width near $8D/3$ keeps that parameter budget comparable. Use a multiple of 64 for configurations you choose. When a test or constructor supplies $F$, use that exact width.

**Paper check.** Suppose the gate preactivation is $[0,2]$ and the value branch is $[7,3]$. The gated result before the down projection is approximately $[0,5.285]$. Work out what happens if you swap which branch receives SiLU.
