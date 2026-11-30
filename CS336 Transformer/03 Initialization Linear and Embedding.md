# 03 · Initialization, Linear, and Embedding

**Handout §3.3, pp. 17–19** · [[00 Start Here]] · Previous: [[02 Batching einsum and notation]] · Next: [[04 Pre-norm block and RMSNorm]]

## 1. Parameters, buffers, activations, and `nn.Module`

| Kind | What it is | Examples in this model |
| --- | --- | --- |
| **Parameter** (`nn.Parameter`) | Trainable state. It is registered with the module, appears in `parameters()` and in `state_dict()`, and the optimizer updates it. | Linear weights, the embedding table, RMSNorm gains |
| **Buffer** (`register_buffer`) | Non-trainable module state that moves with `.to(device)`. With `persistent=False` it is also left out of `state_dict()`. | RoPE cos/sin tables |
| **Activation** | An intermediate result of a forward pass. It is not stored on the module. | Embedded tokens, Q/K/V, attention scores |

Mechanics you need:

- **Call `super().__init__()` first.** Assigning an `nn.Parameter` or a sub-`Module` before that call raises an error.
- **Register submodules by attribute assignment.** For a variable number of blocks, use `nn.ModuleList`. A plain Python list hides the blocks' parameters from `parameters()`, `state_dict()`, `.to()`, and the optimizer.
- **The `state_dict` key** of a parameter is its attribute path, for example `layers.0.attn.q_proj.weight`. The adapters load reference weights by these names, so choose names deliberately. Look at `tests/adapters.py` to see which keys or tensors it passes you.
- **`device` and `dtype` arguments.** Create parameters directly on the requested device and with the requested dtype, for example `torch.empty(shape, device=device, dtype=dtype)`, and then initialize them in place.

## 2. Initialization (§3.3.1)

Good initialization avoids vanishing or exploding activations and gradients. Pre-norm Transformers are "unusually robust" to initialization, but it still affects how fast training converges. Assignment 3 goes deeper. For now, use the handout's settings:

| Parameter | Distribution | Truncation |
| --- | --- | --- |
| Linear weights | $\mathcal N\!\left(0,\ \sigma^2=\dfrac{2}{d_{in}+d_{out}}\right)$ | $[-3\sigma,\ 3\sigma]$ |
| Embedding | $\mathcal N(0,\ 1)$ | $[-3,\ 3]$ |
| RMSNorm gain | All ones, $\mathbb 1$ | None |

**Where $2/(d_{in}+d_{out})$ comes from.** This is Glorot/Xavier initialization. For $y=Wx$ with independent zero-mean entries, $\operatorname{Var}(y_o)=d_{in}\sigma^2\operatorname{Var}(x)$. Keeping the forward variance unchanged needs $\sigma^2=1/d_{in}$. Keeping the backward (gradient) variance unchanged needs $1/d_{out}$. The harmonic compromise is $2/(d_{in}+d_{out})$.

**Why truncate?** Truncation removes rare large outliers in the tails, so no single weight starts out dominating.

> [!warning] `trunc_normal_` API trap
> The signature is `torch.nn.init.trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0)`.
> - It takes the **standard deviation**, not the variance, so pass `std = sqrt(2/(d_in+d_out))`.
> - `a` and `b` are **absolute cutoff values, not multiples of `std`**. The defaults are ±2. For Linear, pass `a = -3*std` and `b = 3*std`. For Embedding, pass `a = -3` and `b = 3`.
> - The function works in place and returns the tensor. Apply it to the underlying tensor, either before wrapping it in `nn.Parameter` or under `torch.no_grad()`.

The official numerical tests load fixed reference weights through the adapters, so initialization does not affect whether they pass. Check your initialization separately. Sample a large Linear and confirm the empirical std is close to $\sigma$ and that $\max|W|\le 3\sigma$.

## 3. Linear module (§3.3.2) · 1 point

$$y = Wx\quad\text{(eq. 3)},\qquad y_o=\sum_{i} W_{o,i}\,x_i,\qquad W\in\mathbb R^{d_{out}\times d_{in}}.$$

There is **no bias**, following most modern LLMs (PaLM, LLaMA). Each output feature is a learned weighted combination of all input features. Each row of $W$ is one "feature detector".

**Recommended interface.**

- `__init__(self, in_features, out_features, device=None, dtype=None)`
  - `in_features: int` is the final dimension of the input.
  - `out_features: int` is the final dimension of the output.
  - `device: torch.device | None` is where to store the parameters.
  - `dtype: torch.dtype | None` is the parameter data type.
- `forward(self, x: torch.Tensor) -> torch.Tensor` applies the linear map. The input has shape `(..., in_features)` and the output has shape `(..., out_features)`.

**Make sure to:**

- subclass `nn.Module`
- call the superclass constructor
- construct and store the parameter as $W$, with shape `(d_out, d_in)`, **not** as $W^\top$, and put it in an `nn.Parameter`
- not use `nn.Linear` or `nn.functional.linear`
- initialize with §3.3.1 and `trunc_normal_`

**Test.** Implement `adapters.run_linear`. It should load the given weights into your module, for example with `Module.load_state_dict`, and then call it. Run `uv run pytest -k test_linear`.

**Why store $W$ and not $W^\top$?** This matches `nn.Linear`'s convention and the reference weights' layout. It also matches the math $y=Wx$. The row-major forward pass is then $xW^\top$ (see [[02 Batching einsum and notation#5. Mathematical notation and memory order (§3.2.1)|§3.2.1]]).

**Paper check.** Let $x=[2,-1]$ and let $W$ have rows $[1,3]$, $[-2,4]$, $[0,5]$, so $W$ is $3\times2$ and $d_{in}=2$, $d_{out}=3$. Then $y=[2-3,\ -4-4,\ 0-5]=[-1,-8,-5]$. Always use **non-square** test shapes: a transposed weight will fail loudly instead of silently giving wrong numbers.

**Batch check.** An input of shape `[2,4,2]` should give an output of shape `[2,4,3]`. The leading dimensions pass through unchanged.

## 4. Embedding module (§3.3.3) · 1 point

An embedding is a **lookup table**. A token ID is a categorical label, not a quantity: token 500 is not "bigger" than token 499. So you **select row `id`** of a learned matrix $E\in\mathbb R^{V\times D}$.

Mathematically, this equals $\text{onehot}(id)^\top E$. Indexing skips building the one-hot vector, which would cost $V$ times more memory and compute.

**Recommended interface.**

- `__init__(self, num_embeddings, embedding_dim, device=None, dtype=None)`
  - `num_embeddings: int` is the vocabulary size $V$.
  - `embedding_dim: int` is $d_{model}$.
  - `device` and `dtype` are as for Linear.
- `forward(self, token_ids: torch.Tensor) -> torch.Tensor` takes a `LongTensor` of shape `(batch_size, sequence_length)`, or any shape, and returns `(..., d_model)`.

**Make sure to:**

- subclass `nn.Module` and call the superclass constructor
- create the matrix as an `nn.Parameter`
- store it with **`d_model` as the final dimension**, i.e. shape `(vocab_size, d_model)`
- not use `nn.Embedding` or `nn.functional.embedding`
- initialize it with $\mathcal N(0,1)$ truncated at $[-3,3]$

**Test.** Implement `adapters.run_embedding` and run `uv run pytest -k test_embedding`.

**Facts to understand:**

- Advanced indexing with an integer tensor of shape `S` on the first axis of a `[V, D]` table returns `S + (D,)`.
- Repeated IDs return the same row. In the backward pass, their gradients **accumulate** into that one row.
- Rows for IDs that do not appear in a batch get **zero gradient** from that batch.
- IDs must be integers (`long`), on the same device as the table, and inside $[0, V)$.

**Paper check.** Take a 4-row table and IDs `[[2,0],[2,3]]`. The output has shape `[2,2,D]`. Positions $(0,0)$ and $(1,0)$ both return row 2. Row 1 receives no gradient, and row 2 receives the sum of two upstream gradients.

## 5. Embedding versus LM head

| | Token embedding | LM head |
| --- | --- | --- |
| Class | Your `Embedding` | Your `Linear(d_model, vocab_size)` |
| Weight shape | `[V, D]` | `[V, D]`, stored as `(d_out, d_in)` |
| Operation | Index (gather) a row | Dot the hidden vector with **every** row |
| Initialization | $\mathcal N(0,1)$, truncated at ±3 | Linear initialization: $\sigma^2=2/(D+V)$ |
| FLOPs | ≈ 0, since it is a memory read | $2\,T\,D\,V$ per sequence |

The weights have the same shape and the operations are opposites. Weight tying, where one matrix is shared between the two, is a well-known trick, but this assignment keeps them **separate**.

## Check yourself

- What happens if you call `trunc_normal_(w, std=s)` and leave `a` and `b` at their defaults?
- Why does a Linear test with a square weight fail to catch a transposed weight?
- Why does `nn.ModuleList` matter for blocks but not for a single Linear attribute?
- Which embedding rows receive gradient from a batch?
