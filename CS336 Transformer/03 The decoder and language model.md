# The decoder and language model

**Handout §§3.1, 3.4, 3.5, pp. 13–14, 19–20, 26–27** · [[00 Start Here]] · Previous: [[02 Attention and RoPE]] · Next: [[04 Python implementation workbook]]

## The handout's architecture diagrams

![Handout figures showing the full language model and the two residual branches of a pre-norm block](assets/handout-transformer-figures.png)

Figures 1 and 2 from the assignment handout, p. 13. Follow the arrows from the bottom. Figure 1 includes the softmax that converts logits to probabilities. The Section 3 LM module returns the scores at the output of the linear head.

## 1. The residual stream

The residual stream is the `[B,T,D]` hidden state that makes its way through the network. Each sublayer computes an update and adds it back. Within a pre-norm block, the sublayers read a normalized version of that stream:

$$u=x+\operatorname{Attention}(\operatorname{RMSNorm}_1(x)),\qquad
y=u+\operatorname{SwiGLU}(\operatorname{RMSNorm}_2(u)).$$

Read the equations in execution order. The first residual carries $x$, and the second carries $u$, which already includes the attention update. The two RMSNorms have distinct learnable gain vectors. Every addition joins two tensors with the same dimensions. Because a branch adds to the stream, it can make a small correction, and setting branch outputs to zero leaves the stream equal to its input. In backpropagation the derivative through the identity term provides a direct gradient path.

```mermaid
flowchart TD
    X["x · residual stream"] --> N1["RMSNorm 1"]
    N1 --> A["Causal attention with RoPE"]
    X --> U["Add · u"]
    A --> U
    U --> N2["RMSNorm 2"]
    N2 --> F["SwiGLU"]
    U --> Y["Add · y"]
    F --> Y
```

## 2. From integer tokens to next-token logits

1. **Embed IDs.** `[B,T]` integer IDs index a table of shape `[V,D]`, yielding `[B,T,D]`.
2. **Apply each decoder block in order.** Every block receives the preceding block's output. Each block has its own trainable projections and norm gains. The position schedule can be shared across blocks.
3. **Apply the final RMSNorm.** It reads the residual stream after the last block and keeps the shape `[B,T,D]`.
4. **Apply the LM head.** The bias-free weight has shape `[V,D]`. It scores every vocabulary entry at each position, yielding logits `[B,T,V]`.

The head produces raw logits, which can be positive or negative. A probability distribution can be formed by taking softmax across the vocabulary. The model adapter expects logits. Cross-entropy and its stable handling of logits are covered in Section 4.

The LM must know vocabulary size, context limit, depth, and the block dimensions. RoPE also needs a base $\Theta$ and head width. Keep the input embedding and output head as separate weights for this assignment's architecture.

## 3. What the model predicts

For tokens `[A,B,C,D]`, a next-token training example can use input `[A,B,C]` and target `[B,C,D]`. Logit row 0 is a distribution over what may follow `A`; row 1 is conditioned on `A,B`; row 2 on `A,B,C`. One causal forward pass evaluates all three contexts. The shift is a property of constructing the training example, so the forward method can preserve the input length.

During generation you use the last available row to select a continuation. During training you already have target IDs for many positions and can use all their rows. The causal mask prevents leakage even though the forward pass receives the entire training input in one tensor.

**Prefix invariance.** Compare two equal-length sequences with the same first $r$ tokens and different endings. Early embeddings match. Each early attention query can use only early keys and values, and each feed-forward and normalization operation acts positionwise. By induction through the blocks the first $r$ logits match, allowing for numerical tolerance. This tests the model property you actually want from the mask.

## 4. Trace a tiny model

Take $B=2$, $T=3$, $V=11$, $D=8$, $H=2$, $F=16$, and $L=2$. This $F$ is deliberately small for a hand-built exercise.

| Stage | Shape |
| --- | --- |
| Token IDs | `[2,3]` |
| Input embedding | `[2,3,8]` |
| Each block's Q/K/V by head | `[2,2,3,4]` each |
| One block's attention probabilities | `[2,2,3,3]` |
| One block's SwiGLU branches | `[2,3,16]` each |
| After either complete block and final norm | `[2,3,8]` |
| Vocabulary logits | `[2,3,11]` |

**Explain from memory.**

- Which operation first mixes information across positions?
- Where do layers use the same operation with different weights?
- Why would moving the normalization after the residual sum change the equation?
- Why do both blocks preserve shape while the LM head changes it?
- If you keep the same architecture but double $T$, which intermediate tensors double in size and which grow fourfold?
