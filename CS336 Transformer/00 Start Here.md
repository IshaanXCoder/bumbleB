# CS336 Assignment 1 · Section 3 study guide

These notes cover **Section 3, Transformer Language Model Architecture**, of the Spring 2026 Assignment 1 handout (version 26.0.3, printed pages 13–28). They follow the handout subsection by subsection. Every equation, interface, "make sure to" requirement, adapter, and test command from those pages appears somewhere in these notes, along with intuition, derivations, worked examples, and pitfalls.

The handout is at `../../Assignments/cs336_assignment1_basics.pdf` relative to this folder.

> [!warning] AI policy (handout p. 1)
> AI tools may answer conceptual questions and give API documentation. They may **not** implement any part of the assignment. That is why these notes contain math, shapes, interfaces, and checks, but no solution code for the deliverables. The written accounting answers are also left for you to compute. The notes give you the formulas and a toy example you can check yourself against.

## Section 3 points

| Handout | Problem | Points | Note |
| --- | --- | ---: | --- |
| §3.3.2, p. 18 | `linear` | 1 | [[03 Initialization Linear and Embedding]] |
| §3.3.3, pp. 18–19 | `embedding` | 1 | [[03 Initialization Linear and Embedding]] |
| §3.4.1, pp. 19–20 | `rmsnorm` | 1 | [[04 Pre-norm block and RMSNorm]] |
| §3.4.2, pp. 21–22 | `positionwise_feedforward` | 2 | [[05 SwiGLU feed-forward]] |
| §3.4.3, pp. 22–23 | `rope` | 2 | [[06 RoPE]] |
| §3.4.4, pp. 23–24 | `softmax` | 1 | [[07 Softmax and scaled dot-product attention]] |
| §3.4.4, pp. 24–25 | `scaled_dot_product_attention` | 5 | [[07 Softmax and scaled dot-product attention]] |
| §3.4.5, pp. 25–26 | `multihead_self_attention` | 5 | [[08 Causal multi-head self-attention]] |
| §3.5, p. 26 | `transformer_block` | 3 | [[09 Transformer block and full LM]] |
| §3.5, pp. 26–27 | `transformer_lm` | 3 | [[09 Transformer block and full LM]] |
| §3.5, pp. 27–28 | `transformer_accounting` (written) | 5 | [[10 Resource accounting]] |
| | **Total** | **29** | |

## Reading order

1. [[01 The language modeling task]] covers §3 intro and §3.1: what an LM computes, the two handout figures, training versus generation, and the logits-versus-probabilities wording.
2. [[02 Batching einsum and notation]] covers §3.2 and §3.2.1: batch-like dimensions, einops and einx, all three handout examples, row-major versus column-vector notation, and the §1 rules on what you may use from PyTorch.
3. [[03 Initialization Linear and Embedding]] covers §3.3: the three initializations, the `trunc_normal_` trap, Linear, and Embedding.
4. [[04 Pre-norm block and RMSNorm]] covers the §3.4 intro and §3.4.1: post-norm versus pre-norm, the residual stream, RMSNorm versus LayerNorm, and the upcasting pattern.
5. [[05 SwiGLU feed-forward]] covers §3.4.2: the ReLU FFN, SiLU, GLU, SwiGLU, and the 8/3 width rule.
6. [[06 RoPE]] covers §3.4.3: rotations, frequencies, indexing conventions, buffers, and the relative-position proof.
7. [[07 Softmax and scaled dot-product attention]] covers §3.4.4: stable softmax, attention, the scaling factor, and masking.
8. [[08 Causal multi-head self-attention]] covers §3.4.5: heads, projections, the causal mask, and where RoPE goes.
9. [[09 Transformer block and full LM]] covers §3.5: block assembly, the full forward pass, a shape trace, and prefix invariance.
10. [[10 Resource accounting]] covers the `transformer_accounting` problem: parameters, memory, FLOPs, and a worksheet.
11. [[11 Implementation workbook]] gives a dependency-ordered checklist, the adapter and test map, and debugging by symptom.
12. [[12 Formula sheet and self-quiz]] is a one-page recap followed by questions to answer from memory.

## How to use these notes

Each component gets one loop. Work in two windows: these notes on one side (Obsidian), your editor and a REPL on the other.

| Step | Where | What you do | Time |
| --- | --- | --- | --- |
| 1. **Read** | Concept note (03–09) | Read the math and intuition. Copy the shape table onto paper. | 15–30 min |
| 2. **Predict** | Paper | Work the note's "Paper check" by hand **before** running anything. | 5–10 min |
| 3. **Play** | REPL / scratch notebook | Run that stage's API snippets in [[11 Implementation workbook]]. Change the numbers and predict each output before you hit enter. | 10 min |
| 4. **Close the notes and implement** | `cs336_basics/` | Write the component from the interface and your paper notes alone. Reopen a note only to look up a specific fact, then close it again. | varies |
| 5. **Verify** | Terminal | Run the stage's local checks from the workbook appendix, then `uv run pytest -k …`. On failure, use the workbook's debugging table. | 5–30 min |
| 6. **Recall** | [[12 Formula sheet and self-quiz]] | Answer that section's quiz questions from memory. Note which ones you missed. | 5 min |

**Tips:**

- **Order matters.** Go 03 → 04 → 05 → 07 → 06 → 08 → 09. Softmax and SDPA (07) come before RoPE (06) in the workbook because RoPE is easier to debug once attention works. Either order is fine, but MHA needs both.
- **Use distinct tiny sizes.** For example $B=2$, $T=3$, $D=8$, $H=2$, $F=16$, $V=11$. A swapped axis then crashes instead of silently passing.
- **Annotate shapes in your own code** with comments or jaxtyping on every tensor line. That habit replaces reading the notes.
- **Read 10 last.** Do the accounting after the LM passes. `check_param_count` confirms your formula against real code.
- **Review with 12.** Before moving on to §4, and before exams, redo the quiz cold and re-derive the √d_k scaling, the RoPE relative proof, and the 8/3 rule on blank paper.
- **Don't copy from 01–10 into code.** The notes contain no solution code by design. If you notice yourself transcribing, close the note and work from the interface spec instead.

## The model at a glance

```mermaid
flowchart TD
    Tokens["Integer token IDs · (B, T)"] --> Emb["Token embedding · (B, T, D)"]
    Emb --> Stack["num_layers pre-norm blocks · (B, T, D)"]
    Stack --> Norm["Final RMSNorm · (B, T, D)"]
    Norm --> Head["LM head (Linear, no bias) · (B, T, V)"]
    Head --> Logits["Next-token logits at every position"]
```

Inside each block:

$$h = x + \operatorname{MHA}(\operatorname{RMSNorm}_1(x)),\qquad y = h + \operatorname{SwiGLU}(\operatorname{RMSNorm}_2(h)).$$

## Notation used everywhere

| Symbol | Code name | Meaning |
| --- | --- | --- |
| $B$ | `batch_size` | Independent sequences in a batch |
| $T$ | `seq_len`, `sequence_length` | Positions in the current input |
| $C$ | `context_length`, `max_seq_len` | Maximum positions the model is built for |
| $D$ | `d_model` | Residual-stream width |
| $F$ | `d_ff` | Inner width of the feed-forward network |
| $H$ | `num_heads` | Attention heads |
| $d_k, d_v$ | `d_k`, `d_v` | Per-head query/key and value widths, both $D/H$ here |
| $V$ | `vocab_size` | Vocabulary size |
| $L$ | `num_layers` | Number of Transformer blocks |
| $\Theta$ | `theta`, `rope_theta` | RoPE base constant |

Inside the attention notes, $V$ also names the **values** matrix. Context makes it clear which one is meant.

## What Section 3 is and is not

Section 3 ends with a forward pass that maps token IDs to logits and with the accounting written problem. Tokenization (§2) produces the IDs. Cross-entropy, AdamW, the training loop, decoding, and checkpointing come later (§§4–6). To test anything in Section 3, small hand-picked integer IDs are enough.
