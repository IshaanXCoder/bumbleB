# 01 · The language modeling task

**Handout §3 intro and §3.1, pp. 13–14** · [[00 Start Here]] · Next: [[02 Batching einsum and notation]]

## 1. What a language model computes

A language model takes a batch of integer token IDs with shape `(batch_size, sequence_length)`. For **every position**, it returns a distribution over the **next** token, with shape `(batch_size, sequence_length, vocab_size)`.

Position $i$'s output is a prediction for token $i+1$, and it is conditioned only on tokens $1..i$. One forward pass therefore makes $T$ predictions at once, each with a different context length.

$$p_\theta(x_{i+1}\mid x_1,\dots,x_i)\quad\text{for } i=1,\dots,T.$$

> [!note] "Distribution" versus "logits"
> On p. 13 the handout says the LM "returns a (batched) normalized probability distribution". The §3.5 problem (p. 26), Figure 1's "Linear (Output Embedding)" box, and the tests all expect **unnormalized logits**: the raw output of the LM head, with **no softmax**. The softmax in Figure 1 is conceptual. In §4, cross-entropy consumes the logits directly, because a combined log-softmax is numerically safer. Your `TransformerLM.forward` should return logits.

## 2. Training versus generation

**Training (§4).** The forward pass sees the whole input at once. For a sequence `[A, B, C, D]`, use input `[A, B, C]` and targets `[B, C, D]`:

| Output row | Context the model may use | Target |
| --- | --- | --- |
| 0 | `A` | `B` |
| 1 | `A B` | `C` |
| 2 | `A B C` | `D` |

The shift belongs to how the dataset builds examples. The model's forward pass keeps the input length unchanged. The **causal mask** (see [[08 Causal multi-head self-attention]]) ensures row $i$ cannot peek at tokens after $i$. Without it, the task becomes trivial: the model could copy the next token straight from its input.

**Generation (§6, inference).** The loop is:

1. Run the model on the current sequence.
2. Take the distribution at the **last** position only.
3. Choose a token, for example with argmax (greedy decoding) or by sampling with a temperature or top-p rule.
4. Append the chosen token and repeat until an end-of-text token appears or a length limit is reached.

The sequence must stay within `context_length`, because RoPE tables are built only that far (see [[06 RoPE]]).

## 3. The two handout figures

![Handout figures 1 and 2](assets/handout-transformer-figures.png)

Read both figures from the bottom up.

**Figure 1 (whole LM):**

1. Inputs (token IDs) go into the token embedding.
2. The result passes through `num_layers` Transformer blocks.
3. A final **Norm** is applied.
4. **Linear (Output Embedding)**, also called the **LM head**, produces logits. The figure then shows a softmax that gives output probabilities.

**Figure 2 (one pre-norm block):** the input has shape `(batch_size, seq_len, d_model)`.

1. The first branch applies Norm, then causal multi-head self-attention with RoPE, then Add.
2. The second branch applies Norm, then the position-wise feed-forward network, then Add.
3. The output has shape `(batch_size, seq_len, d_model)`, the same as the input.

## 4. §3.1 component by component

### Token embeddings

The token embedding converts IDs into vectors that carry **token identity**. Figure 1 shows them as red blocks. The shape goes from `(batch_size, sequence_length)` integers to `(batch_size, sequence_length, d_model)` floats.

The embedding layer contains **no positional information**. In this architecture, position enters only through RoPE inside attention. There is no learned or sinusoidal absolute position embedding added at the input, which differs from GPT-2 and the original Transformer.

When §3.5 says to "follow our description of the embedding in Section 3.1.0.1", it means this token-embeddings paragraph. That section number is an artifact of how the handout was built.

### Pre-norm Transformer blocks

The model contains `num_layers` blocks that share the same **structure** but have **separate weights**. Each block maps `(B, T, D)` to `(B, T, D)`. Every block:

- **aggregates information across positions**, through self-attention, which is the only operation that mixes positions
- **transforms each position non-linearly**, through the feed-forward network, which acts on each position independently

### Final normalization

Because the blocks are pre-norm, the residual stream itself is never normalized inside a block. A final RMSNorm after the last block puts the output at a sensible scale before the head. See [[04 Pre-norm block and RMSNorm]].

### LM head (output embedding)

The LM head is a standard learned linear map from `d_model` to `vocab_size`. It produces next-token logits, as in Radford et al., GPT-1, eq. 2. In this assignment it is **not tied** to the input embedding. The two `[V, D]` matrices are separate parameters, which matters for parameter counting in [[10 Resource accounting]].

## 5. Why decoder-only and causal?

A **decoder-only** model has no separate encoder. One stack of causal self-attention blocks reads the prefix and predicts what comes next. This one objective, next-token prediction over a large corpus, is what GPT-style models are trained on, and it is what you will train in §§4–7.

Its key structural property is **prefix invariance**. Changing tokens after position $i$ cannot change the logits at positions $\le i$. [[09 Transformer block and full LM]] shows how to test this property.

## Check yourself

- What are the input and output shapes and dtypes of the full LM?
- Which operation is the only one that mixes information across positions?
- Where does positional information enter the model?
- During generation, which output row do you use, and why?
- Why does the forward pass return logits instead of probabilities?
