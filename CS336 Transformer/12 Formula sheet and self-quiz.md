# 12 · Formula sheet and self-quiz

[[00 Start Here]] · Previous: [[11 Implementation workbook]]

## Formula sheet

| Component | Formula | Params | Shapes |
| --- | --- | --- | --- |
| Linear | $y=Wx$, implemented as $xW^\top$ | $d_{in}d_{out}$ | $W$: `(out, in)` · `(..., in) → (..., out)` |
| Linear init | $\mathcal N(0, \frac{2}{d_{in}+d_{out}})$, truncated at $\pm3\sigma$ | | |
| Embedding | $E[\text{id}]$ | $VD$ | `(V, D)` · `(...) → (..., D)` |
| Embedding init | $\mathcal N(0,1)$, truncated at $\pm3$ | | |
| RMSNorm | $\dfrac{a_i}{\sqrt{\frac1D\sum a^2+\varepsilon}}\,g_i$, computed in fp32 | $D$ (init 1) | `(..., D) → (..., D)` |
| SiLU | $x\,\sigma(x)$ | 0 | elementwise |
| SwiGLU | $W_2(\operatorname{SiLU}(W_1x)\odot W_3x)$ | $3DF$ | $W_{1,3}$: `(F, D)`, $W_2$: `(D, F)` |
| $d_{ff}$ | $\approx\frac83D$, rounded to a multiple of 64 | | |
| Softmax | $e^{v_i-\max v}/\sum_j e^{v_j-\max v}$ | 0 | any `dim` |
| SDPA | $\operatorname{softmax}(QK^\top/\sqrt{d_k}+\text{mask})V$ | 0 | `(..., n, d_k), (..., m, d_k), (..., m, d_v) → (..., n, d_v)` |
| Mask | True = attend. False → $-\infty$ before softmax. | | `(n, m)` |
| Causal mask | $M_{ij}=[j\le i]$ | | `(T, T)` |
| RoPE angle | $\phi_{p,r}=p\,\Theta^{-2r/d_k}$, $r=0..d_k/2-1$ | 0 (buffers) | tables `(max_seq_len, d_k/2)` |
| RoPE pair | $(a,b)\mapsto(a\cos\phi-b\sin\phi,\ a\sin\phi+b\cos\phi)$, pairs $(2r,2r+1)$ | | `(..., T, d_k)` |
| MHA | $W_O\operatorname{Concat}_h\operatorname{Attn}(R Q_h, R K_h, V_h)$ | $4D^2$ | $d_k=d_v=D/H$ |
| Block | $h=x+\operatorname{MHA}(N_1x)$, $y=h+\operatorname{FFN}(N_2h)$ | $4D^2+3DF+2D$ | `(B, T, D)` |
| LM | Emb → $L$ blocks → Norm → Linear | $L(\cdot)+2VD+D$ | `(B, T) → (B, T, V)` logits |
| Matmul FLOPs | $(m\times n)(n\times p)$ costs $2mnp$ | | |
| Forward FLOPs | $L(8TD^2+4T^2D+6TDF)+2TDV$ | | per sequence |

## Self-quiz

Answer each question from memory, then check the linked note.

**Big picture** ([[01 The language modeling task]])

1. What do the LM's input and output look like, including shapes and dtypes? Does it output probabilities?
2. Which single operation type mixes information across positions?
3. Why would the training objective become trivial without a causal mask?

**Notation** ([[02 Batching einsum and notation]])

4. In an einsum pattern, which axes get summed?
5. Name three functions from `torch.nn` you may use and three you may not.
6. Why is `.view` sometimes illegal after `.transpose`?

**Linear and Embedding** ([[03 Initialization Linear and Embedding]])

7. What two mistakes are easy to make with `trunc_normal_`?
8. Why store $W$ and not $W^\top$?
9. How is an embedding lookup the same as a one-hot matmul, and why is it implemented as indexing instead?

**Norms** ([[04 Pre-norm block and RMSNorm]])

10. Give the pre-norm and post-norm equations. Why is pre-norm more stable?
11. Why does RMSNorm upcast? Why put $\varepsilon$ inside the square root?
12. How is RMSNorm different from LayerNorm?

**FFN** ([[05 SwiGLU feed-forward]])

13. Write SwiGLU and say which weight is the down projection.
14. Derive the 8/3 factor.
15. In what two ways is SiLU different from ReLU?

**RoPE** ([[06 RoPE]])

16. Prove that the rotated dot product depends only on $j-i$.
17. Is the pairing adjacent or half-split? What goes wrong if you use the other one?
18. Why buffers, why `persistent=False`, and why can the tables be shared across layers?
19. Why are values not rotated?

**Attention** ([[07 Softmax and scaled dot-product attention]] · [[08 Causal multi-head self-attention]])

20. Derive $\sqrt{d_k}$ from a variance argument.
21. Why mask before softmax and not after?
22. Trace every shape from `[B, T, D]` through MHA and back.
23. Why does one $D\times D$ matmul compute Q for all heads at once?

**Assembly** ([[09 Transformer block and full LM]])

24. Which tensor does the second RMSNorm read, and which tensor does the second residual add to?
25. Which test proves the mask is right at the level of the whole model?
26. Why `ModuleList`?

**Accounting** ([[10 Resource accounting]])

27. Write $P_{\text{total}}$ and $\text{FLOPs}_{\text{fwd}}$.
28. Which terms are linear in $T$ and which are quadratic? What happens at 16× context?
29. As $D$ and $L$ grow at fixed $T$, which components' shares increase and which decrease?
30. Compute the toy configuration's numbers (1,496 parameters and 8,784 FLOPs) without looking.
