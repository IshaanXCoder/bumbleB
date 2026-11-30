# 06 · Rotary position embeddings (RoPE)

**Handout §3.4.3, pp. 22–23** · [[00 Start Here]] · Previous: [[05 SwiGLU feed-forward]] · Next: [[07 Softmax and scaled dot-product attention]]

## 1. Why the model needs position at all

Attention without position information is **permutation-equivariant**. Shuffling the keys and values together leaves each query's output unchanged, because attention computes a weighted *set* average. Without help, the model cannot tell "dog bites man" from "man bites dog". Something must inject order.

| Approach | Where position enters | Used by |
| --- | --- | --- |
| Sinusoidal absolute | Added to the embeddings | Original Transformer |
| Learned absolute | A learned `[C, D]` table added to the embeddings | GPT-2 |
| **Rotary (RoPE)** | **Rotates $q$ and $k$ inside every attention layer** | LLaMA, Qwen, and this assignment |

RoPE (Su et al., 2021) makes the query–key score depend on the **relative offset** $j-i$, with no learned parameters.

## 2. The handout's definition

Take a query $q^{(i)}=W_qx^{(i)}\in\mathbb R^d$ at position $i$. The rotated query is $q'^{(i)}=R^iq^{(i)}$. $R^i$ rotates each **pair of adjacent elements** $q^{(i)}_{2k-1:2k}$ as a 2-D vector by the angle

$$\theta_{i,k}=\frac{i}{\Theta^{(2k-2)/d}},\qquad k\in\{1,\dots,d/2\}.$$

Each 2×2 block of the rotation is, from eq. (8),

$$R^i_k=\begin{pmatrix}\cos\theta_{i,k} & -\sin\theta_{i,k}\\ \sin\theta_{i,k} & \cos\theta_{i,k}\end{pmatrix}.$$

From eq. (9), the full $d\times d$ matrix is block-diagonal, with $R^i_1,\dots,R^i_{d/2}$ on the diagonal and 2×2 zero blocks everywhere else:

$$R^i=\operatorname{diag}\bigl(R^i_1,\ R^i_2,\ \dots,\ R^i_{d/2}\bigr).$$

Keys get exactly the same treatment, using their own position: $k'^{(j)}=R^jk^{(j)}$.

### Converting to 0-indexed code

The handout's $k$ is **1-indexed**, and its pairs are elements $(2k-1, 2k)$ in 1-indexed terms. In Python with $r=k-1\in\{0,\dots,d/2-1\}$:

| Handout | 0-indexed code |
| --- | --- |
| Pair $k$: elements $2k-1,\ 2k$ | Pair $r$: elements $2r,\ 2r+1$, i.e. `x[..., 0::2]` and `x[..., 1::2]` |
| $\theta_{i,k}=i\,\Theta^{-(2k-2)/d}$ | $\phi_{i,r}=i\,\Theta^{-2r/d}$ |
| Frequency of pair 1 | Pair 0 has frequency $\Theta^0 = 1$, i.e. one radian per position |

For each pair $(a,b)=(x_{2r},x_{2r+1})$:

$$a' = a\cos\phi - b\sin\phi,\qquad b' = a\sin\phi + b\cos\phi.$$

> [!warning] Interleaved versus half-split pairing
> This handout pairs **adjacent** features: (0,1), (2,3), and so on. That is the "interleaved" convention, as in the original RoPE paper and Meta's LLaMA code. Many other codebases, such as GPT-NeoX and HuggingFace's `rotate_half`, pair feature $r$ with feature $r+d/2$ instead. Both are valid RoPE, but they give **different numbers**. The test snapshot expects the handout's adjacent pairing.

## 3. Why rotations give relative position

Rotation matrices are orthogonal, $R^\top=R^{-1}$, and rotations in the same plane compose by adding angles, $R^{-i}R^{j}=R^{j-i}$. Therefore

$$\bigl(R^iq\bigr)^\top\bigl(R^jk\bigr)=q^\top (R^{i})^\top R^{j}k=q^\top R^{j-i}k.$$

The score depends on positions **only through $j-i$**. Shifting both positions by the same amount changes nothing. Rotations also preserve length, $\|R^iq\|=\|q\|$, so RoPE never rescales the vectors.

**Complex-number view.** Treat each pair as $z=a+ib$. Rotation is then multiplication: $z' = z\,e^{i\phi}$. The real dot product of two rotated pairs equals $\operatorname{Re}\bigl(z_q\overline{z_k}\,e^{i(\phi_i-\phi_j)}\bigr)$. Only the phase difference survives.

**Frequencies are multi-scale, like a clock with many hands.** Pair $r$ rotates at $\Theta^{-2r/d}$ radians per token, so its wavelength is $2\pi\,\Theta^{2r/d}$ tokens. With $d=8$ and $\Theta=10000$, the wavelengths are about $6.3,\ 63,\ 628,\ 6283$ tokens. Fast pairs resolve nearby offsets. Slow pairs stay nearly unchanged across long ranges and can carry content-matching signal over long distances. A larger $\Theta$ stretches all the wavelengths. Long-context models raise $\Theta$ for this reason.

**What RoPE does not promise.** The relative-only property holds for the rotation itself. Hidden states still depend on the whole causal prefix, so the full model is not translation-invariant.

## 4. Efficient implementation, without code

- **Never build the $d\times d$ matrix.** $R^i$ is block-diagonal, so the transform is elementwise multiplies by $\cos$ and $\sin$ on the even and odd halves of each pair. That costs $O(d)$ instead of $O(d^2)$ per vector.
- **Precompute** $\cos\phi_{i,r}$ and $\sin\phi_{i,r}$ for $i\in[0, \text{max\_seq\_len})$ and $r\in[0,d/2)$. Each table has shape `[max_seq_len, d_k/2]`. The angle table is the outer product of the positions with the inverse frequencies.
- **Store the tables as buffers, not parameters:** `self.register_buffer("name", tensor, persistent=False)`. They are fixed, not learned. They follow `.to(device)`. `persistent=False` keeps them out of `state_dict`, so loading reference weights does not expect them.
- **Share the tables.** The values depend only on $(\Theta, d_k, \text{max\_seq\_len})$, so one RoPE module can serve every layer, every head, and every batch.
- **RoPE has no learnable parameters.**
- **In `forward`, index by position.** Use `token_positions` to select rows, `cos[token_positions]`, which gives shape `(..., seq_len, d_k/2)`. Do not assume positions are `0..T-1`. They may be offset, repeated, or in any order.
- **Precision.** Compute the angles in float32. At large positions, low precision causes visible errors.

### Recommended interface

- `__init__(self, theta: float, d_k: int, max_seq_len: int, device=None)`
  - `theta` is $\Theta$, typically 10000.
  - `d_k` is the query/key width the rotation is applied to. In MHA this is the **per-head** width, and it must be even.
  - `max_seq_len` is the largest position the tables cover. Set it to the LM's `context_length`.
  - `device` is where the buffers live.
- `forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor`
  - `x` has shape `(..., seq_len, d_k)`, with **any number** of leading batch dimensions.
  - `token_positions` has shape `(..., seq_len)`.
  - The output has the same shape as `x`.

**Test.** Implement `adapters.run_rope` and run `uv run pytest -k test_rope`.

### Broadcasting with heads

Inside MHA, $q$ has shape `[B, H, T, d_k]`, while positions are often `[T]` or `[B, T]`.

- Positions `[T]` give tables of shape `[T, d_k/2]`, which broadcast over $B$ and $H$ automatically.
- Positions `[B, T]` give `[B, T, d_k/2]`. Insert a head axis to get `[B, 1, T, d_k/2]`, or it will try to line up $B$ with $H$.
- **Every head gets the same rotation** for a given position. In RoPE, the head axis behaves like a batch dimension.

## 5. Paper checks

All checks use $\Theta=10000$.

- **Position 0 is the identity.** All angles are 0, so $\cos=1$ and $\sin=0$.
- **Quarter turn.** $(1,0)$ rotated by $\pi/2$ gives $(0,1)$.
- **$d=4$ frequencies.** They are $[1,\ 0.01]$. At position 1, $[1,0,1,0]$ becomes $[\cos1,\ \sin1,\ \cos0.01,\ \sin0.01]\approx[0.5403,\ 0.8415,\ 0.99995,\ 0.0100]$.
- **Relative invariance ($d=4$).** Take $q=[1,2,-1,0.5]$ and $k=[0.3,-1,2,1]$. The rotated dot product is $\approx0.46945$ for positions $(i,j)=(2,5)$ and also for $(4,7)$, since both have offset 3. The unrotated dot product is $-3.2$, so the rotation really changed the score.
- **Norm preservation.** $\|R^iq\|=\|q\|$ for every $i$.
- **Diagnosing failures.** If position 0 passes but other positions fail, check in this order: the pairing convention, the sign of the $\sin$ terms, the frequency exponent ($2r/d$, not $r/d$), and whether you used `token_positions` instead of `arange`.

## 6. Where RoPE is applied

- **Apply it to Q and K, never to V.** Position should influence *who attends to whom* (the scores) and not *what is retrieved*. The value payload stays content-only.
- **Apply it after splitting into heads**, with $d_k = D/H$, and before computing $QK^\top$.
- **Apply it in every layer**, using the same tables.

## Check yourself

- Prove $(R^iq)^\top(R^jk)=q^\top R^{j-i}k$.
- Write the angle for 0-indexed pair $r$ at position $p$.
- Why use a buffer instead of an `nn.Parameter`? Why `persistent=False`?
- What table shape do you index into, and what shape comes out for `token_positions` of shape `[B, T]`?
- Why not rotate the values?
