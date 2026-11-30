# 11 · Implementation workbook

**Handout §1, §§3.2–3.5** · [[00 Start Here]] · Previous: [[10 Resource accounting]] · Next: [[12 Formula sheet and self-quiz]]

Work through the stages in dependency order. Each stage has the same five steps:

1. **Read** the concept note.
2. **Predict** the result on paper.
3. **Play** with the PyTorch API snippets.
4. **Implement** it yourself in `cs336_basics/`.
5. **Verify** with the local checks and the official test.

> [!info] What the snippets are and are not
> The snippets show **PyTorch and einops behavior on toy tensors**: how an API works and what shape comes out. They are **not** the deliverables. Nothing below implements Linear, RMSNorm, RoPE, attention, or the block. That part is yours, per the handout's AI policy. Run the snippets in a REPL or a scratch notebook **outside** `cs336_basics/`. Every snippet was run with torch 2.x and einops 0.8, and the `# ->` comments show the real outputs.

Shared imports for every snippet:

```python
import math, torch
from torch import nn
from einops import rearrange, einsum
```

---

## Stage 0 · Setup and `nn.Module` mechanics

- [ ] Clone `stanford-cs336/assignment1-basics` at the revision matching handout v26.0.3. Follow its README to set up `uv`.
- [ ] Read `AGENTS.md`, the adapter stubs, and the matching test calls. Note the argument names, shapes, and whether positions are passed in.
- [ ] Run `uv run pytest --collect-only -q`. Failing stub tests are expected at the start.
- [ ] Re-read [[02 Batching einsum and notation#1. What you may use from PyTorch (§1, p. 1)|what you may use]].
- [ ] Choose a file layout. One suggestion: `layers.py` for Linear, Embedding, RMSNorm, and SwiGLU; `attention.py` for softmax, SDPA, RoPE, and MHA; `model.py` for the block and the LM.
- [ ] Create `scratch/checks.py` from the [[#Appendix · local check helpers]] at the end of this note. Keep it out of `cs336_basics/` and out of `tests/`.

**Snippet: what gets registered.** `state_dict` keys come from attribute paths. A plain Python list hides parameters from the module.

```python
class Toy(nn.Module):
    def __init__(self):
        super().__init__()                      # must come first
        self.scale = nn.Parameter(torch.ones(3))
        self.kids = nn.ModuleList([nn.Module() for _ in range(2)])
        self.hidden = [nn.Module()]             # plain list: NOT registered
        for k in self.kids: k.w = nn.Parameter(torch.zeros(2))
        self.hidden[0].w = nn.Parameter(torch.zeros(2))

toy = Toy()
list(toy.state_dict().keys())                 # -> ['scale', 'kids.0.w', 'kids.1.w']
sum(p.numel() for p in toy.parameters())      # -> 7   (hidden[0].w is missing)
```

---

## Stage 1 · Linear and Embedding · [[03 Initialization Linear and Embedding]]

**Snippet: `trunc_normal_` with absolute bounds, and the default-bounds trap.**

```python
d_in, d_out = 512, 256
std = math.sqrt(2 / (d_in + d_out))                # 0.0510
w = torch.empty(d_out, d_in)                       # (out, in), the stored layout
nn.init.trunc_normal_(w, mean=0.0, std=std, a=-3*std, b=3*std)
w.std(), w.abs().max()                             # -> ~0.0502, 0.1530  (limit 0.1531)

bad = torch.empty(d_out, d_in)
nn.init.trunc_normal_(bad, std=std)                # default a=-2, b=2 are ABSOLUTE
bad.abs().max()                                    # -> ~0.22, beyond 3σ: no truncation happened
```

**Snippet: einsum contraction on a `(..., d_in)` input** (handout example 1). Compare it with `@`:

```python
x = torch.randn(2, 4, d_in)
y = einsum(x, w, "... d_in, d_out d_in -> ... d_out")
y.shape, torch.allclose(y, x @ w.T, atol=1e-5)     # -> (2, 4, 256), True
```

**Snippet: integer indexing returns `S + (D,)`, and gradients accumulate for repeated rows.**

```python
table = torch.arange(12.).reshape(4, 3).requires_grad_()
ids = torch.tensor([[2, 0], [2, 3]])
out = table[ids]
out.shape                                          # -> (2, 2, 3)
out.sum().backward()
table.grad[:, 0]                                   # -> [1., 0., 2., 1.]  row 2 used twice, row 1 never
```

**Checklist:**

- [ ] Predict on paper: $x=[2,-1]$ with rows $[1,3],[-2,4],[0,5]$ gives $[-1,-8,-5]$.
- [ ] Implement `Linear` and `Embedding` yourself (interfaces in note 03).
- [ ] Verify: the hand example matches; non-square shapes work; a `[2,4,2]` input gives `[2,4,3]`; the initialization statistics match the first snippet.
- [ ] Wire `run_linear` and `run_embedding`. Run `uv run pytest -k test_linear` and `-k test_embedding`.

---

## Stage 2 · RMSNorm and SwiGLU · [[04 Pre-norm block and RMSNorm]] · [[05 SwiGLU feed-forward]]

**Snippet: `keepdim` decides whether a reduction broadcasts back.**

```python
a = torch.randn(2, 3, 5)
a.sum(-1).shape                    # -> (2, 3)      won't broadcast against (2, 3, 5)
a.sum(-1, keepdim=True).shape      # -> (2, 3, 1)   broadcasts over the last axis
```

**Snippet: float16 overflow, and why to compute the statistics in float32.**

```python
h = torch.tensor([300.0], dtype=torch.float16)
h * h                               # -> inf   (fp16 max is 65504)
h.float() * h.float()               # -> 90000.  fine in fp32
torch.finfo(torch.float16).max      # -> 65504.0
```

The squared value itself still cannot be stored back in fp16. That is the point: do the whole normalization in fp32, and cast only the **normalized** result back.

**Snippet: `torch.sigmoid` is allowed and saturates safely.**

```python
torch.sigmoid(torch.tensor([-1000., 0., 1000.]))   # -> [0.0, 0.5, 1.0], no overflow
```

**Checklist:**

- [ ] Predict: $[3,4]$ gives $[0.849,1.131]$; SwiGLU with gate $[0,2]$ and value $[7,3]$ gives $[0,5.285]$.
- [ ] Implement `RMSNorm` (upcast, $\varepsilon$ inside the root, `keepdim`) and `SwiGLU` (SiLU on $W_1$ only, $W_2$ maps down).
- [ ] Verify: scale invariance; the zero vector gives zero; an fp16 input of 300 gives a finite output in fp16; the output dtype equals the input dtype; swapping the SwiGLU branches changes the answer.
- [ ] Run `-k test_rmsnorm` and `-k test_swiglu`.

---

## Stage 3 · Softmax and SDPA · [[07 Softmax and scaled dot-product attention]]

**Snippet: the overflow you are guarding against.**

```python
v = torch.tensor([1000., 1001., 1002.])
torch.exp(v)                        # -> [inf, inf, inf]
torch.exp(v) / torch.exp(v).sum()   # -> [nan, nan, nan]
```

**Snippet: max along a dimension.** `amax` returns a tensor, and `max(dim=)` returns a named tuple.

```python
m = torch.randn(2, 3, 4)
m.amax(dim=-1, keepdim=True).shape     # -> (2, 3, 1)
type(torch.max(m, dim=-1)).__name__    # -> 'max'  (values, indices): use .values
```

**Snippet: transpose only the last two axes.**

```python
k = torch.randn(2, 5, 4)
k.transpose(-2, -1).shape, k.mT.shape  # -> (2, 4, 5) both.  Avoid k.T on >2-D tensors.
```

**Snippet: boolean masks and `-inf`.**

```python
s = torch.zeros(1, 3)
mask = torch.tensor([[True, True, False]])        # True = may attend
s.masked_fill(~mask, float("-inf"))               # -> [[0., 0., -inf]]
torch.exp(torch.tensor(float("-inf")))            # -> 0.
row = torch.full((3,), float("-inf")); row - row.max()   # -> [nan, nan, nan]  fully-masked row
```

**Checklist:**

- [ ] Predict: `[1000,1001,1002]` gives `[0.090,0.245,0.665]`; equal scores give the mean of the values; mask `[T,T,F]` gives the mean of the first two values.
- [ ] Implement `softmax(x, dim)` and `scaled_dot_product_attention(Q, K, V, mask=None)`.
- [ ] Verify: compare against `torch.softmax` on random input for several `dim` values (only as a reference, never in your implementation). Use $n\ne m$ and $d_v\ne d_k$. A 4-D call should equal stacked 3-D calls.
- [ ] Run `-k test_softmax_matches_pytorch` and `-k test_scaled_dot_product_attention`. The second also matches the 4-D test.

---

## Stage 4 · RoPE · [[06 RoPE]]

**Snippet: non-persistent buffers** are registered and follow `.to()`, but stay out of `state_dict`.

```python
class Holder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.arange(6.).reshape(3, 2), persistent=False)

hb = Holder()
list(hb.state_dict().keys())             # -> []
[n for n, _ in hb.named_buffers()]       # -> ['table']
```

**Snippet: outer product of two 1-D tensors** (positions × frequencies), two ways.

```python
pos, inv = torch.arange(4.), torch.tensor([1.0, 0.01])
torch.outer(pos, inv).shape                    # -> (4, 2)
einsum(pos, inv, "t, f -> t f").shape          # -> (4, 2)
```

**Snippet: indexing a table with a position tensor of any shape.**

```python
tab = torch.arange(10.).reshape(5, 2)          # (max_len, d/2)
tp = torch.tensor([[3, 0, 3], [1, 2, 4]])      # (..., seq) positions: any order, repeats OK
tab[tp].shape                                  # -> (2, 3, 2)
```

**Snippet: de-interleave and re-interleave adjacent pairs.**

```python
z = torch.arange(8.)
ev, od = z[..., 0::2], z[..., 1::2]              # -> [0,2,4,6], [1,3,5,7]
torch.stack((ev, od), dim=-1).flatten(-2)       # -> [0,1,2,...,7]  round-trips
rearrange(z, "(p two) -> p two", two=2)         # -> [[0,1],[2,3],[4,5],[6,7]]  pairs as rows
```

**Checklist:**

- [ ] Predict: $d=4$ at position 1 maps $[1,0,1,0]$ to $[0.5403, 0.8415, 0.99995, 0.0100]$.
- [ ] Implement `RotaryPositionalEmbedding(theta, d_k, max_seq_len, device)` with `forward(x, token_positions)`.
- [ ] Verify: `check_rope_relative(lambda x, p: my_rope(x, p))` from the appendix; the paper example; several leading dimensions; non-consecutive and repeated positions.
- [ ] Run `-k test_rope`.

---

## Stage 5 · Causal multi-head self-attention · [[08 Causal multi-head self-attention]]

**Snippet: two ways to build the causal mask** (True = may attend).

```python
T = 4
~torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
# -> [[T,F,F,F],
#     [T,T,F,F],
#     [T,T,T,F],
#     [T,T,T,T]]
i = torch.arange(T)
torch.equal(i[:, None] >= i[None, :], torch.tril(torch.ones(T, T, dtype=torch.bool)))  # -> True
```

**Snippet: head split and merge round-trip,** and why a raw reshape is wrong.

```python
B, T, H, d = 2, 4, 3, 2
xx = torch.arange(B * T * H * d).reshape(B, T, H * d)
heads = rearrange(xx, "b t (h d) -> b h t d", h=H)
heads.shape, heads[0, 1, 0]                      # -> (2, 3, 4, 2), [2, 3]  head 1 = features 2..3
back = rearrange(heads, "b h t d -> b t (h d)")
torch.equal(back, xx)                            # -> True
torch.equal(heads.reshape(B, T, H * d), xx)      # -> False  scrambled!
```

**Snippet: broadcasting a `(T, T)` mask over `(B, H, T, T)`, and adding a head axis to per-example tables.**

```python
causal = i[:, None] >= i[None, :]
torch.zeros(B, H, T, T).masked_fill(~causal, float("-inf")).shape   # -> (2, 3, 4, 4)
per_ex = torch.zeros(B, T, d // 2)                                   # e.g. cos[token_positions] for (B, T)
per_ex[:, None].shape, rearrange(per_ex, "b t f -> b 1 t f").shape   # -> (2, 1, 4, 1) both
```

**Checklist:**

- [ ] Predict: the shape ledger for $B=2$, $T=3$, $D=8$, $H=2$ (scores `[2,2,3,3]`).
- [ ] Implement causal MHA: three projections plus $W_O$ using your Linear, your SDPA, and RoPE on Q and K after the split.
- [ ] Verify: the split/merge round-trip; with $T=1$ the output is $W_O(v)$; changing the last token leaves earlier outputs unchanged.
- [ ] Run `-k test_multihead_self_attention`, plus any RoPE variant in the checkout.

---

## Stage 6 · Transformer block · [[09 Transformer block and full LM]]

- [ ] Predict: zeroing both output projections makes the block the identity.
- [ ] Implement: two RMSNorms, MHA, and SwiGLU. The second residual adds to $h$.
- [ ] Verify: `check_identity_block(my_block, D, zero_names=(...your W_O and W_2 names...))`.
- [ ] Map every key of the adapter's weight dictionary. Run `-k test_transformer_block`.

---

## Stage 7 · Transformer LM · [[09 Transformer block and full LM]]

**Snippet: `[block] * L` shares one module instead of making L blocks.**

```python
blk = nn.Module(); blk.w = nn.Parameter(torch.zeros(3))
shared = nn.ModuleList([blk] * 4)                       # same object 4 times
fresh = nn.ModuleList([nn.Module() for _ in range(4)])
for f in fresh: f.w = nn.Parameter(torch.zeros(3))
sum(p.numel() for p in shared.parameters())             # -> 3   (deduplicated!)
sum(p.numel() for p in fresh.parameters())              # -> 12
```

**Checklist:**

- [ ] Predict: the toy configuration ($V=11$, $D=8$, $H=2$, $F=16$, $L=2$) has 1,496 parameters and `[2,3]` IDs give `[2,3,11]` logits.
- [ ] Implement: the embedding, a `ModuleList` of distinct blocks, the final norm, and the head. Size RoPE from `context_length`. Positions are `arange(T)`. Return logits.
- [ ] Verify with the appendix helpers:

```python
from checks import *
lm = MyTransformerLM(vocab_size=11, context_length=16, d_model=8, num_layers=2,
                     num_heads=2, d_ff=16, rope_theta=10000.)   # your class and arg names
check_param_count(lm, V=11, D=8, F=16, L=2)     # -> param count OK: 1,496
check_returns_logits(lm, 11)
check_prefix_invariance(lm, 11)
check_batch_independence(lm, 11)
check_grads(lm, 11)
```

- [ ] Also try $B=1$, $T=1$, and $T=$ `context_length`.
- [ ] Run `-k test_transformer_lm`, then every Section 3 selector again.
- [ ] Do the written accounting in [[10 Resource accounting]]. `check_param_count` also confirms your formula.

---

## Adapter and test map

| Problem | Adapter | `uv run pytest -k …` |
| --- | --- | --- |
| `linear` | `run_linear` | `test_linear` |
| `embedding` | `run_embedding` | `test_embedding` |
| `rmsnorm` | `run_rmsnorm` | `test_rmsnorm` |
| `positionwise_feedforward` | `run_swiglu` | `test_swiglu` |
| `rope` | `run_rope` | `test_rope` |
| `softmax` | `run_softmax` | `test_softmax_matches_pytorch` |
| `scaled_dot_product_attention` (3-D) | `run_scaled_dot_product_attention` | `test_scaled_dot_product_attention` |
| `scaled_dot_product_attention` (4-D) | `run_scaled_dot_product_attention` | `test_4d_scaled_dot_product_attention` |
| `multihead_self_attention` | `run_multihead_self_attention` | `test_multihead_self_attention` |
| `transformer_block` | `run_transformer_block` | `test_transformer_block` |
| `transformer_lm` | `run_transformer_lm` | `test_transformer_lm` |

## Debugging by symptom

| Symptom | First thing to inspect |
| --- | --- |
| Right shapes, wrong values everywhere | How the adapter maps weights to your parameters (names, transposes) |
| Linear works only with square weights | The stored orientation `(out, in)` and the transpose in `forward` |
| Initialization range is wrong | `trunc_normal_`: `a` and `b` were passed as multiples of σ, or the variance was passed as `std` |
| RMSNorm statistics mixed across tokens | The reduction axis and `keepdim` |
| RMSNorm in FP16 gives inf, 0, or NaN | The input was not cast to float32 before squaring |
| RMSNorm slightly off | $\varepsilon$ is outside the root, or a sum was used instead of a mean |
| SwiGLU close but wrong | SiLU on the wrong branch, or `w1`, `w2`, `w3` swapped |
| Softmax rows don't sum to 1 | Max and sum taken over different dimensions, or `keepdim` missing |
| Masked attention gives NaN | Inverted mask polarity, a fully masked row, or masking after softmax |
| Attention works only in 3-D | `.T` used instead of `transpose(-2, -1)`, or a reduction over a batch axis |
| RoPE: position 0 passes, others fail | Half-split vs adjacent pairing, the sign of sin, or a $2r/d$ exponent error |
| RoPE fails with batched positions | Positions `[B, T]` need a head axis, giving `[B, 1, T, …]` |
| Heads scrambled with the right shape | Merged before moving $H$ back next to $d$ |
| Earlier logits change with the suffix | Mask orientation, or something mixing positions outside attention |
| LM output rows sum to 1 | A softmax was applied. Return logits. |
| Missing parameters or optimizer state | A Python list instead of `ModuleList`, or `[block] * L` |
| Device mismatch | IDs, positions, the mask, RoPE buffers, and weights |

When a snapshot test fails, find the **earliest** intermediate tensor that disagrees. Check its shape, then dtype, then device, then a few values. Fix that against a hand-computed case before going further.

---

## Appendix · local check helpers

Save this as `scratch/checks.py`, outside `cs336_basics/` and `tests/`. These are **tests of your code**, not parts of it. Each helper takes your own module or callable and asserts a property that the notes derive. The helpers themselves were tested on stand-in models: they pass correct behavior, and they catch a leaky "model" and a broken rotation.

```python
"""Sanity checks for YOUR Section 3 modules. Pass in your own objects/callables."""
import torch


def check_prefix_invariance(lm, vocab_size, T=8, r=5, B=2, atol=1e-5):
    """Logits at positions < r must not depend on tokens at positions >= r."""
    torch.manual_seed(0)
    a = torch.randint(vocab_size, (B, T))
    b = a.clone()
    b[:, r:] = torch.randint(vocab_size, (B, T - r))
    with torch.no_grad():
        la, lb = lm(a), lm(b)
    assert torch.allclose(la[:, :r], lb[:, :r], atol=atol), "future tokens leak into the past"
    print("prefix invariance OK")


def check_batch_independence(lm, vocab_size, T=8, atol=1e-5):
    """Changing sequence 1 must not change sequence 0's logits."""
    a = torch.randint(vocab_size, (2, T))
    b = a.clone()
    b[1] = torch.randint(vocab_size, (T,))
    with torch.no_grad():
        assert torch.allclose(lm(a)[0], lm(b)[0], atol=atol), "batch elements interact"
    print("batch independence OK")


def check_rope_relative(rope_fn, d_k=8, atol=1e-4):
    """rope_fn(x, positions) -> rotated x. Dot products should depend only on the offset."""
    torch.manual_seed(0)
    q, k = torch.randn(1, d_k), torch.randn(1, d_k)
    rot = lambda v, p: rope_fn(v, torch.tensor([p]))
    s1 = (rot(q, 2) * rot(k, 5)).sum()
    s2 = (rot(q, 4) * rot(k, 7)).sum()
    assert torch.allclose(s1, s2, atol=atol), (s1, s2)
    assert torch.allclose(rot(q, 0), q, atol=atol), "position 0 must be identity"
    assert torch.allclose(rot(q, 9).norm(), q.norm(), atol=atol), "rotation must keep norm"
    print("RoPE relative/identity/norm OK")


def check_param_count(model, V, D, F, L):
    expected = L * (4 * D * D + 3 * D * F + 2 * D) + 2 * V * D + D
    got = sum(p.numel() for p in model.parameters())
    assert got == expected, f"got {got}, formula says {expected}"
    print(f"param count OK: {got:,}")


def check_grads(lm, vocab_size, T=4):
    lm.zero_grad()
    lm(torch.randint(vocab_size, (2, T))).sum().backward()
    missing = [n for n, p in lm.named_parameters() if p.grad is None]
    bad = [n for n, p in lm.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not missing and not bad, (missing, bad)
    print("gradients present and finite")


def check_returns_logits(lm, vocab_size, T=4):
    with torch.no_grad():
        out = lm(torch.randint(vocab_size, (2, T)))
    assert out.shape == (2, T, vocab_size), out.shape
    assert not torch.allclose(out.sum(-1), torch.ones(2, T)), "rows sum to 1: did you softmax?"
    print("returns logits OK")


def check_identity_block(block, D, zero_names=("w2", "output_proj", "o_proj")):
    """Zero the output projections of both sublayers; block must become identity.
    Edit zero_names to match YOUR parameter names."""
    with torch.no_grad():
        hit = [n for n, p in block.named_parameters() if any(z in n for z in zero_names)]
        assert hit, "no parameter matched zero_names; edit them"
        for n, p in block.named_parameters():
            if n in hit:
                p.zero_()
        x = torch.randn(2, 5, D)
        assert torch.allclose(block(x), x), "residual wiring is off"
    print(f"identity block OK (zeroed {hit})")
```
