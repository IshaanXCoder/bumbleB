# 10 · Resource accounting (`transformer_accounting`)

**Handout §3.5, "Resource accounting", pp. 27–28** · [[00 Start Here]] · Previous: [[09 Transformer block and full LM]] · Next: [[11 Implementation workbook]]

This is a 5-point **written** problem. These notes give the method, the formulas, and a toy example you can check yourself against. The final numbers are left for you, per the course AI policy.

## 1. Approach

Almost all the FLOPs in a Transformer go to **matrix multiplies**. The handout's procedure:

1. List every matrix multiply in one forward pass.
2. Convert each one to FLOPs.

**Rule:** for $A\in\mathbb R^{m\times n}$ and $B\in\mathbb R^{n\times p}$, computing $AB$ costs **$2mnp$ FLOPs**.

*Why:* each of the $mp$ output entries is the dot product $A[i,:]\cdot B[:,j]$, which takes $n$ multiplies and about $n$ adds, so $2n$ FLOPs. In total that is $(2n)(mp)=2mnp$.

**For a batched or broadcast matmul**, multiply by the number of independent products. For example, $H$ heads times $B$ sequences.

## 2. Keep three quantities separate

| Quantity | Depends on | Unit |
| --- | --- | --- |
| **Trainable parameters** | Architecture only: $V$, $D$, $F$, $L$. **Not** $T$ or $B$. | Count |
| **Weight memory** | Parameter count × bytes per element (FP32 = 4 bytes) | Bytes. State GB ($10^9$) or GiB ($2^{30}$) explicitly. |
| **Forward FLOPs** | Architecture **and** $T$ (and $B$) | FLOPs |

The RoPE sin/cos tables are non-persistent **buffers**, not trainable parameters, and they are small. Activations, gradients, and optimizer state are not part of "memory required to just load this model".

## 3. Parameter ledger

| Component | Shape | Count | Multiplicity |
| --- | --- | --- | --- |
| Token embedding | `[V, D]` | $VD$ | 1 |
| $W_Q, W_K, W_V, W_O$ | `[D, D]` each | $4D^2$ | per block |
| SwiGLU $W_1, W_3$ | `[F, D]` each | $2DF$ | per block |
| SwiGLU $W_2$ | `[D, F]` | $DF$ | per block |
| RMSNorm gains (2 per block) | `[D]` each | $2D$ | per block |
| Final RMSNorm gain | `[D]` | $D$ | 1 |
| LM head (untied) | `[V, D]` | $VD$ | 1 |

$$P_{\text{block}}=4D^2+3DF+2D,\qquad \boxed{P_{\text{total}}=L\,(4D^2+3DF+2D)+2VD+D}$$

There are no biases, no positional parameters (RoPE), and no mask parameters. The heads do **not** add parameters, because each head is a slice of the full projections.

**FP32 load memory** is $4\,P_{\text{total}}$ bytes.

## 4. Forward-pass FLOP ledger (one sequence of length $T$)

| # | Matrix multiply | Shapes | FLOPs |
| --- | --- | --- | --- |
| 1 | Q, K, V projections | `[T,D]×[D,D]`, ×3 | $6TD^2$ per block |
| 2 | Output projection $W_O$ | `[T,D]×[D,D]` | $2TD^2$ per block |
| 3 | Scores $QK^\top$ | `[T,d_k]×[d_k,T]`, ×H heads | $2T^2d_kH=2T^2D$ per block |
| 4 | Weighted values $PV$ | `[T,T]×[T,d_k]`, ×H heads | $2T^2D$ per block |
| 5 | SwiGLU $W_1$ and $W_3$ | `[T,D]×[D,F]`, ×2 | $4TDF$ per block |
| 6 | SwiGLU $W_2$ | `[T,F]×[F,D]` | $2TDF$ per block |
| 7 | LM head | `[T,D]×[D,V]` | $2TDV$ once |

$$\boxed{\text{FLOPs}_{\text{fwd}}=L\left(8TD^2+4T^2D+6TDF\right)+2TDV}$$

For a batch of $B$ sequences, multiply by $B$.

**What is excluded, and why.**

- The embedding lookup is indexing, with about 0 FLOPs.
- RMSNorm, RoPE, softmax, masking, SiLU, the gating product, and the residual adds are all elementwise, $O(TD)$ or $O(T^2H)$. They are negligible next to the matmuls.
- The causal mask does **not** halve the attention FLOPs in this dense implementation. The full $T\times T$ matrix is computed and then masked.

State these assumptions in your write-up.

**Sanity identity.** The non-attention terms equal $2T\times(\text{matmul weights})$, because every weight takes part in exactly one multiply-add per token:

$$8TD^2+6TDF=2T(4D^2+3DF),\qquad 2TDV=2T(VD).$$

This is the origin of the "forward ≈ 2 × parameters FLOPs per token" rule of thumb. The attention $T^2$ term is the part it leaves out.

## 5. Toy check: reproduce these numbers before scaling up

$V=11$, $D=8$, $H=2$, $F=16$, $L=2$, $T=3$:

| Quantity | Value |
| --- | --- |
| Parameters per block: $4\cdot64+3\cdot8\cdot16+2\cdot8$ | **656** |
| Total parameters: $2\cdot656+2\cdot11\cdot8+8$ | **1,496** |
| Matmul FLOPs per block: $8\cdot3\cdot64+4\cdot9\cdot8+6\cdot3\cdot8\cdot16$ | **4,128** |
| Total forward FLOPs: $2\cdot4128+2\cdot3\cdot8\cdot11$ | **8,784** |

Once your model is built, check the parameter count by summing `p.numel()` over your model's `parameters()`.

## 6. The problem, part by part

**Configuration for (a)–(c), GPT-2 XL-shaped:** `vocab_size` 50,257, `context_length` 1,024, `num_layers` 48, `d_model` 1,600, `num_heads` 25, `d_ff` 4,288 (the multiple of 64 nearest to $\frac83\cdot1600$).

| Part | Question | Deliverable | Self-check |
| --- | --- | --- | --- |
| (a) | Trainable parameters, and FP32 memory just to load the model | 1–2 sentences | Include **both** $V\times D$ matrices and all $2L+1$ gains. State GB or GiB. |
| (b) | List the forward-pass matmuls and give total FLOPs at $T=1024$ | A list with descriptions, plus the total | All 7 rows of §4. Multiply per-block terms by $L$. |
| (c) | Which parts need the most FLOPs? | 1–2 sentences | Back it with numbers or percentages from (b). |
| (d) | Repeat for GPT-2 small (12 L, 768 D, 12 H), medium (24, 1024, 16), and large (36, 1280, 20). How do the proportions change with size? | Per model, a component breakdown as a share of total FLOPs, plus 1–2 sentences | Same $V$, the same $T=1024$, the same grouping |
| (e) | XL with `context_length` 16,384: how do the total and the shares change? | 1–2 sentences | Recompute both the linear and the quadratic terms; the shares use the **new** total |

> [!note] $d_{ff}$ for part (d) is not given
> The handout lists only $L$, $D$, and $H$ for small, medium, and large. The natural choice for "our assignment architecture" is the same rule as XL: the multiple of 64 nearest to $\frac83 D$. Real GPT-2 used $4D$ with a non-gated MLP. **State your assumption** in the write-up.

### Worksheet

| Config | $L$ | $D$ | $H$ | $T$ | $F$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 12 | 768 | 12 | 1,024 | derive |
| Medium | 24 | 1,024 | 16 | 1,024 | derive |
| Large | 36 | 1,280 | 20 | 1,024 | derive |
| XL | 48 | 1,600 | 25 | 1,024 | 4,288 |
| XL long | 48 | 1,600 | 25 | 16,384 | 4,288 |

| Config | Attn proj ($8LTD^2$) | Attn $T^2$ ($4LT^2D$) | FFN ($6LTDF$) | LM head ($2TDV$) | Total | Largest |
| --- | --- | --- | --- | --- | --- | --- |
| Small | | | | | | |
| Medium | | | | | | |
| Large | | | | | | |
| XL | | | | | | |
| XL long | | | | | | |

A share is a component's FLOPs divided by the total, times 100. After rounding, the shares should sum to about 100.

### Reasoning guide for (d) and (e)

At fixed $T$ and $V$, with $F\propto D$:

| Term | Scales like |
| --- | --- |
| Attention projections $8LTD^2$ | $LD^2$ |
| FFN $6LTDF$ (with $F\approx\frac83D$) | $LD^2$ |
| Attention scores and values $4LT^2D$ | $LD$ |
| LM head $2TDV$ | $D$, independent of $L$ |

Prompts to reason through yourself:

- Which terms grow faster than $L\cdot D$?
- What is the ratio of the FFN term to the projection term when $F\approx\frac83D$?
- Does the LM head's share depend on depth?

Confirm each answer against your computed table.

Useful ratios at fixed $T$:

- attention-$T^2$ to projections: $4T^2D : 8TD^2 = T : 2D$
- LM head to the whole stack: $V$ compared with $L\cdot(\dots)$

For (e), going from $T$ to $rT$ (here $r=16$):

- the linear-in-$T$ terms (projections, FFN, LM head) are multiplied by $r$
- the attention-$T^2$ term is multiplied by $r^2=256$

So the total grows by a factor **between** 16 and 256. Which end it is closer to depends on the original mix, so compute it. Then recompute every share against the **new** total, and say which components gain and which lose. You cannot get the total ratio from $T^2$ alone.

## 7. Beyond the handout (context for later sections)

- **Backward ≈ 2× forward** in FLOPs. One training step therefore costs about $3\times$ the forward pass, which gives the "$6\times$ params × tokens" estimate of training FLOPs.
- **Training memory** is much larger than weight memory. With AdamW you also store gradients (1×) and two moment buffers (2×), plus activations, which grow with $B\,T\,D\,L$ and $B\,H\,T^2\,L$.

## Check yourself

- Derive $2mnp$.
- Write $P_{\text{total}}$ and $\text{FLOPs}_{\text{fwd}}$ from memory.
- Why do the attention $T^2$ terms not depend on $H$?
- Why does the LM head's share fall as models get deeper?
- Explain why 16× the context gives neither 16× nor 256× the FLOPs.
