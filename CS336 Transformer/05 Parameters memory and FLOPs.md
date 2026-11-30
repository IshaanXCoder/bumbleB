# Parameters, memory, and FLOPs

**Handout §3.5, pp. 27–28** · [[00 Start Here]] · Previous: [[04 Python implementation workbook]]

`transformer_accounting` is a five-point written problem. Do the bookkeeping for the **assignment architecture at GPT-2 sizes**. Its components and weights determine the counts. Use this note to derive the answers and check your reasoning with a small independent example.

## 1. Keep three quantities separate

- **Trainable parameters** count elements in learned tensors. Batch size and context length can change the forward computation while leaving these counts fixed.
- **Weight memory** counts bytes needed to store those learned elements. One FP32 element uses 4 bytes. Divide bytes by $10^9$ for GB or by $2^{30}$ for GiB and label the unit. RoPE tables are buffers. If describing literal runtime footprint, account for them separately along with activations and any framework overhead.
- **FLOPs** count operations for a specified forward pass. The handout's approximate rule is $2mnp$ for `[m,n] × [n,p]`. It counts each multiply and add as a separate operation. Apply it to the matrix multiplies the question asks you to enumerate.

## 2. Build a parameter ledger

For each row, write down the count of scalar values in one tensor and its multiplicity. Each decoder block has independent weights. Each head owns a slice of the full projection, so a full projection already includes all heads.

| Trainable component | Shape per tensor | Multiplicity |
| --- | --- | ---: |
| Token embedding | `[V,D]` | 1 |
| Q, K, V, and O projections | `[D,D]` each | 4 per block |
| SwiGLU gate and value projections | `[F,D]` each | 2 per block |
| SwiGLU down projection | `[D,F]` | 1 per block |
| Pre-attention and pre-FFN gains | `[D]` each | 2 per block |
| Final RMSNorm gain | `[D]` | 1 |
| Vocabulary head | `[V,D]` | 1 |

Each block contributes $4D^2+3DF+2D$ parameters. For the whole model, multiply by $L$ and add the two vocabulary matrices and final gain. No additional trainable bias, causal mask, or rotary term enters this count.

## 3. Build a matrix-multiply ledger

Use one sequence of length $T$. If an experiment has $B$ equally long sequences, multiply the per-sequence FLOPs by $B$. For a projection, the leading matrix dimension $T$ counts tokens. For attention, two dimensions count positions.

| Operation | Matrix shapes in the multiplication | FLOPs |
| --- | --- | ---: |
| Q, K, V, O projections, combined | `[T,D] × [D,D]`, four times | $8TD^2$ per block |
| Score matrices | `[T,K] × [K,T]` for each head | $2HT^2K$ per block |
| Weighted values | `[T,T] × [T,K]` for each head | $2HT^2K$ per block |
| Gate and value expansion | `[T,D] × [D,F]`, twice | $4TDF$ per block |
| Down projection | `[T,F] × [F,D]` | $2TDF$ per block |
| Vocabulary projection | `[T,D] × [D,V]` | $2TDV$ once |

Since $HK=D$, the two attention products combine to $4T^2D$ per block for dense operations. This implementation computes dense score and value products and uses masking between them. A kernel that skips parts of the triangle would use a different counting assumption. The token embedding uses indexing. Norms, rotations, masking, softmax, residual adds, and elementwise gates use real compute but fall outside this matrix-multiply ledger.

**Check on a toy configuration.** Use $V=11$, $D=8$, $H=2$, $F=16$, $L=2$, $T=3$. One block has $656$ parameters and $4{,}128$ matrix-multiply FLOPs. The model has $1{,}496$ parameters and $8{,}784$ matrix-multiply FLOPs. Work through the ledger to reproduce these values before using larger dimensions. For code you wrote yourself, the trainable parameter total can be cross-checked by summing element counts of registered trainable parameters.

## 4. Fill out the handout worksheet

Use $V=50{,}257$ and $T=C=1{,}024$ for the four size comparisons. Match the handout's feed-forward width convention by choosing the nearest multiple of 64 to $8D/3$. The handout specifies $F=4{,}288$ for XL.

| Configuration | Blocks | Width | Heads | Context | FFN width |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 small-sized | 12 | 768 | 12 | 1,024 | Derive |
| GPT-2 medium-sized | 24 | 1,024 | 16 | 1,024 | Derive |
| GPT-2 large-sized | 36 | 1,280 | 20 | 1,024 | Derive |
| GPT-2 XL-sized | 48 | 1,600 | 25 | 1,024 | 4,288 |
| GPT-2 XL-sized, long context | 48 | 1,600 | 25 | 16,384 | 4,288 |

| Configuration | Q/K/V/O | Score and value products | SwiGLU | LM head | Total | Largest share |
| --- | --- | --- | --- | --- | --- | --- |
| Small |  |  |  |  |  |  |
| Medium |  |  |  |  |  |  |
| Large |  |  |  |  |  |  |
| XL |  |  |  |  |  |  |
| XL, long context |  |  |  |  |  |  |

Keep the same component grouping for each row. Multiply per-block terms by $L$ before computing shares. Report a component's percentage as its FLOPs divided by total FLOPs, times 100. With rounding, the percentages should sum to about 100.

## 5. Match each written deliverable

| Part | What to turn in | Self-check |
| --- | --- | --- |
| (a) | One or two sentences with XL trainable parameters and FP32 weight memory | Count both vocabulary matrices and all three kinds of norm gain. State the byte unit. |
| (b) | List the forward matrix multiplies with descriptions and report their total for XL at full context | Count the four attention projections, the two attention products, the three SwiGLU projections, and the single vocabulary head. |
| (c) | One or two sentences identifying the largest contributors | Cite the counts or shares that establish the ordering. |
| (d) | A component FLOP proportion breakdown for small, medium, and large, and one or two sentences explaining how the shares change with size | Compare all models at the same vocabulary and context, and use the same component grouping as for XL. |
| (e) | One or two sentences on the change in total FLOPs and relative component shares when XL has context 16,384 | Derive the new total from both the linear and quadratic terms. Compute the new share using the new denominator. |

For (d), explain the change using the formulas. If $F$ is proportional to $D$, the per-block SwiGLU and Q/K/V/O terms scale with $D^2$ at fixed context. The score and value products scale with $D$ at fixed context. The vocabulary projection runs once regardless of depth. For (e), increasing $T$ by a factor $r$ multiplies the per-token projection terms by $r$ and the score and value terms by $r^2$. The total ratio depends on the original mixture. This is why examining only the growth rate of $T^2$ cannot give the total forward-pass ratio.
