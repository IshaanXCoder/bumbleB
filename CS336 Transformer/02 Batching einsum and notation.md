# 02 · Batching, einsum, and notation

**Handout §1 (what you can use), §3.2, §3.2.1, pp. 1, 14–17** · [[00 Start Here]] · Previous: [[01 The language modeling task]] · Next: [[03 Initialization Linear and Embedding]]

## 1. What you may use from PyTorch (§1, p. 1)

You may **not** use anything from `torch.nn`, `torch.nn.functional`, or `torch.optim` **except** the following:

- `torch.nn.Parameter`
- container classes in `torch.nn`: `Module`, `ModuleList`, `Sequential`, `ModuleDict`, `ParameterList`, and so on
- the `torch.optim.Optimizer` base class, which you will use in §4

Everything outside those namespaces is allowed, including:

- tensor operations: `torch.einsum`, `torch.matmul` and `@`, `torch.exp`, `torch.sigmoid`, `torch.rsqrt`, `torch.triu`, `torch.arange`, `torch.where`, `Tensor.masked_fill`, `torch.cos`, and `torch.sin`
- einops and einx, which are already installed

`torch.nn.init.trunc_normal_` is inside `torch.nn`. It is a **sanctioned exception**, because §3.3.1 explicitly tells you to use it.

Off limits: `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `nn.LayerNorm`, `F.softmax`, `F.silu`, `F.scaled_dot_product_attention`, `nn.MultiheadAttention`, and similar.

**Rule of thumb from the handout:** "When in doubt, consider if using it compromises the 'from-scratch' ethos." Ask on Slack if unsure. `torch.sigmoid` is explicitly allowed for SwiGLU (p. 22).

**Code layout (p. 2):**

- Your code goes in `cs336_basics/`.
- `tests/adapters.py` is glue only, with no substantive logic. Each `run_*` function constructs your module, loads the given weights, and calls it.
- Do not edit `test_*.py`.

## 2. Batch-like dimensions (§3.2)

A Transformer repeats the same computation over many independent "batch-like" axes:

| Batch-like axis | Why it is batch-like |
| --- | --- |
| Batch elements | The same forward pass applies to every sequence |
| Sequence positions | RMSNorm, the FFN, and every Linear act identically and independently on each position |
| Attention heads | Each head runs the same attention operation on its own slice |

Many PyTorch operations accept **extra leading dimensions** and broadcast the operation over them. For example, with a data tensor of shape `(batch, seq, d_model)` and $A$ of shape `(d_model, d_model)`, `D @ A` performs a batched matrix multiply over the `(batch, seq)` dimensions.

**Design rule:** assume every function may receive additional leading batch-like dimensions, and keep those dimensions at the **front** of the shape. Your Linear, RMSNorm, SwiGLU, RoPE, softmax, and attention should all work on `(..., d)` inputs. The 4-D attention test exists to check this.

## 3. einsum and rearrange

Almost every ML operation is either **dimension juggling** (reshape, transpose, split, merge) or **tensor contraction** (sums of products), with occasional pointwise nonlinearities in between. einops expresses both kinds of operation with named axes.

| Operation | What it does |
| --- | --- |
| `einsum(a, b, "pattern -> out")` | Contracts (sums over) every axis name that does **not** appear in the output. Axes in the output are kept. A name shared by both inputs and kept in the output is batched over. |
| `rearrange(x, "pattern -> out")` | Reorders, splits `(h d)`, or merges axes. No arithmetic. |
| `...` | "Any number of leading dimensions". This makes code agnostic to batch rank. |
| `1` in a pattern | Inserts a size-1 axis for broadcasting |
| `(a b)` | A merged axis. On the input side of `rearrange` you must pass the size of one factor, e.g. `h=num_heads`. |

The handout recommends:

- **einops** if einsum notation is new to you
- **einx**, which is more general, if you already know einops

Footnote 4 says einx is less battle-tested, so fall back to einops plus plain PyTorch if you hit einx bugs. For other tensors, consider **jaxtyping** shape annotations such as `Float[Tensor, "batch seq d_model"]`. Despite the name, jaxtyping works with PyTorch. With einsum notation, the handout says, "documentation is implementation".

### Handout example 1 · batched matrix multiply

```python
Y = D @ A.T
# Hard to tell the input and output shapes and what they mean.

Y = einsum(D, A, "batch sequence d_in, d_out d_in -> batch sequence d_out")
# Or, any leading dims on D, A constrained:
Y = einsum(D, A, "... d_in, d_out d_in -> ... d_out")
```

`d_in` is missing from the output, so it is summed over. That is exactly $y_o=\sum_i A_{o,i}x_i$, the Linear layer of [[03 Initialization Linear and Embedding]].

### Handout example 2 · broadcasting with rearrange

Here `images` has shape `(64, 128, 128, 3)` and there are 10 dim factors `dim_by = linspace(0, 1, 10)`. The goal is 10 dimmed copies of every image.

```python
dim_value    = rearrange(dim_by, "dim_value -> 1 dim_value 1 1 1")
images_rearr = rearrange(images, "b height width channel -> b 1 height width channel")
dimmed_images = images_rearr * dim_value          # (64, 10, 128, 128, 3)

# Or in one go:
dimmed_images = einsum(images, dim_by,
    "batch height width channel, dim_value -> batch dim_value height width channel")
```

No axis is summed, because every input axis appears in the output, so `einsum` here is just an outer-product broadcast. This is the same mechanism you will use to broadcast a `[T, T]` mask over `[B, H, T, T]` scores, or `[T, d/2]` cos/sin tables over `[B, H, T, d/2]`.

### Handout example 3 · mixing across pixels

The goal is to apply $B$ with shape `(H·W, H·W)` across all pixels independently for each channel.

```python
# Manual: view -> transpose -> matmul -> transpose -> view (5 steps, easy to get wrong)
channels_first = rearrange(channels_last, "batch height width channel -> batch channel (height width)")
channels_first_transformed = einsum(channels_first, B,
    "batch channel pixel_in, pixel_out pixel_in -> batch channel pixel_out")
channels_last_transformed = rearrange(channels_first_transformed,
    "batch channel (height width) -> batch height width channel", height=height, width=width)

# einx, all at once:
einx.dot("batch row_in col_in channel, (row_out col_out) (row_in col_in)"
         "-> batch row_out col_out channel", channels_last, B, col_in=width, col_out=width)
```

The pattern from this example appears again in multi-head attention: you **split** `d_model` into `(heads d_head)`, move `heads` forward, do per-head work, and then **merge** it back.

> [!tip] Performance
> Assignment 2 covers the performance implications. For now, the handout says einsum notation is "almost always better than the alternative".

## 4. Reshape versus transpose (pitfall)

- `reshape` and `view` regroup elements **in memory order**. They never change which number sits next to which.
- `transpose` and `permute` relabel axes and change strides. After them the tensor is usually **non-contiguous**, so `.view` raises an error. Use `.reshape`, `.contiguous().view`, or `rearrange` instead.
- The classic bug: going from `(B, H, T, d)` back to `(B, T, D)` with only a reshape. The shape matches, but the values are scrambled across positions. You must move `H` back next to `d` **first**, giving `(B, T, H, d)`, and then merge.

**Exercise:** take `x = arange(24)` with shape `(2, 3, 4)`. Write the result of `reshape(2, 4, 3)` and of `transpose(1, 2)` by hand. Explain why they differ even though both have shape `(2, 4, 3)`.

## 5. Mathematical notation and memory order (§3.2.1)

| Convention | Linear map | Where batch goes | Used by |
| --- | --- | --- | --- |
| Row vectors, eq. (1) | $y = xW^\top$, with $x\in\mathbb R^{1\times d_{in}}$ | First: $X\in\mathbb R^{\text{batch}\times d_{in}}$ | Most ML papers and code, and row-major NumPy/PyTorch |
| Column vectors, eq. (2) | $y = Wx$, with $x\in\mathbb R^{d_{in}}$ | Last: $\tilde X\in\mathbb R^{d_{in}\times\text{batch}}$ | Linear-algebra texts and **this handout's math** |

In both conventions, $W\in\mathbb R^{d_{out}\times d_{in}}$, stored row-major.

The handout writes math with **column vectors**, as in $y=Wx$ (eq. 3). PyTorch tensors are row-major with the batch dimension first. With plain matmul, the code is therefore `x @ W.T`. With einsum, the transpose question goes away as long as you label `d_out d_in` correctly.

Aside from the handout: MATLAB, Julia, and Fortran are column-major, so batch dimensions come last there. Python and C are row-major.

## 6. Broadcasting rules (quick reference)

Shapes are aligned **from the right**. Each pair of sizes must either be equal or have one size equal to 1. Missing leading dimensions count as 1.

| A | B | Result | Use in this assignment |
| --- | --- | --- | --- |
| `(B, T, D)` | `(D,)` | `(B, T, D)` | RMSNorm gain |
| `(B, T, D)` | `(B, T, 1)` | `(B, T, D)` | RMSNorm denominator (`keepdim=True`) |
| `(B, H, T, T)` | `(T, T)` | `(B, H, T, T)` | Causal mask over batch and heads |
| `(B, H, T, d/2)` | `(T, d/2)` | `(B, H, T, d/2)` | RoPE cos/sin with shared positions |
| `(B, H, T, d/2)` | `(B, 1, T, d/2)` | `(B, H, T, d/2)` | RoPE with per-example positions; the head axis is inserted as 1 |

## Check yourself

- In `"... d_in, d_out d_in -> ... d_out"`, which axis is summed, and why?
- Why is `x @ W.T` correct when $W$ is stored as `(d_out, d_in)`?
- Give two allowed functions and two forbidden functions for computing softmax.
- What goes wrong if you merge heads before moving the head axis back?
