"""CS336 A1 Section 3 reference implementation (study copy).

Follows the handout rules: no nn.Linear / F.linear / nn.Embedding / F.softmax /
F.scaled_dot_product_attention inside the modules. Built-ins appear only in
the self-check at the bottom. Attribute names (q_proj, output_proj, ln1, ffn.w1,
token_embeddings, layers, ln_final, lm_head) are chosen so a state_dict from the
tests can load directly -- confirm against tests/adapters.py in your checkout.
Run:  python reference_impl.py
"""
import math

import torch
import torch.nn as nn
from einops import einsum, rearrange


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        # Store W as (out, in), NOT W^T.
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x):
        # y = W x  (column view)  ==  x W^T  (row-major code view)
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids):
        return self.weight[token_ids]  # (..., T) -> (..., T, d_model)


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        result = x / rms * self.weight
        return result.to(in_dtype)


def silu(x):
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device, dtype)  # gate branch (gets SiLU)
        self.w2 = Linear(d_ff, d_model, device, dtype)  # down projection
        self.w3 = Linear(d_model, d_ff, device, dtype)  # value branch

    def forward(self, x):
        return self.w2(silu(self.w1(x)) * self.w3(x))


def d_ff_for(d_model):
    """Multiple of 64 nearest to 8/3 * d_model."""
    return 64 * round(8 * d_model / 3 / 64)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        assert d_k % 2 == 0
        inv_freq = theta ** (-torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)  # (d_k/2,)
        pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)  # (max_seq_len,)
        angles = einsum(pos, inv_freq, "i, k -> i k")  # (max_seq_len, d_k/2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, token_positions):
        cos = self.cos[token_positions]  # (..., T, d_k/2)
        sin = self.sin[token_positions]
        x_even, x_odd = x[..., 0::2], x[..., 1::2]  # adjacent pairs (2r, 2r+1)
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        # interleave back: (..., d/2, 2) -> (..., d)
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(x.dtype)


def softmax(x, dim):
    x = x - x.amax(dim=dim, keepdim=True)
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = einsum(Q, K, "... n d, ... m d -> ... n m") / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))  # True = attend
    return einsum(softmax(scores, dim=-1), V, "... n m, ... m d -> ... n d")


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)
        self.rope = (
            RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device)
            if theta is not None and max_seq_len is not None
            else None
        )

    def forward(self, x, token_positions=None):
        T = x.shape[-2]
        split = lambda t: rearrange(t, "... t (h d) -> ... h t d", h=self.num_heads)
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(T, device=x.device)
            if token_positions.dim() > 1:  # (B, T) -> (B, 1, T): head axis is a batch axis
                token_positions = token_positions.unsqueeze(-2)
            q, k = self.rope(q, token_positions), self.rope(k, token_positions)  # not v
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, causal)
        return self.output_proj(rearrange(out, "... h t d -> ... t (h d)"))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, max_seq_len, theta, device, dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(self, x, token_positions=None):
        h = x + self.attn(self.ln1(x), token_positions)
        return h + self.ffn(self.ln2(h))


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff,
                 rope_theta, device=None, dtype=None):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta, device, dtype)
            for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)

    def forward(self, token_ids):
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x))  # logits, NOT probabilities


def param_formula(V, D, L, F):
    return L * (4 * D * D + 3 * D * F + 2 * D) + 2 * V * D + D


if __name__ == "__main__":
    import torch.nn.functional as F
    torch.manual_seed(0)
    close = lambda a, b: torch.allclose(a, b, atol=1e-5, rtol=1e-4)

    lin = Linear(4, 3)
    x = torch.randn(2, 5, 4)
    assert close(lin(x), F.linear(x, lin.weight)) and lin.weight.shape == (3, 4)
    assert lin.weight.abs().max() <= 3 * math.sqrt(2 / 7) + 1e-6

    emb = Embedding(11, 8)
    ids = torch.tensor([[3, 3, 0], [10, 1, 3]])
    assert close(emb(ids), F.embedding(ids, emb.weight))

    norm = RMSNorm(2)
    assert torch.allclose(norm(torch.tensor([3.0, 4.0])), torch.tensor([0.8485, 1.1314]), atol=1e-4)
    assert torch.isfinite(norm(torch.full((2,), 300.0, dtype=torch.float16))).all()

    assert close(silu(x), F.silu(x))
    assert [d_ff_for(d) for d in (768, 1024, 1280, 1600)] == [2048, 2752, 3392, 4288]

    s = torch.randn(3, 7) * 100
    assert close(softmax(s, 0), F.softmax(s, 0)) and close(softmax(s, -1), F.softmax(s, -1))

    Q, K, Vv = torch.randn(2, 3, 4, 8), torch.randn(2, 3, 6, 8), torch.randn(2, 3, 6, 5)
    m = torch.rand(4, 6) > 0.3
    m[:, 0] = True
    assert close(scaled_dot_product_attention(Q, K, Vv, m), F.scaled_dot_product_attention(Q, K, Vv, attn_mask=m))

    # RoPE: efficient version == explicit block-diagonal R^i (handout eq. 8-9)
    d, theta = 8, 10000.0
    rope = RotaryPositionalEmbedding(theta, d, 16)
    xq, pos = torch.randn(5, d), torch.tensor([0, 3, 3, 9, 15])
    ref = []
    for v, i in zip(xq, pos.tolist()):
        R = torch.zeros(d, d)
        for k in range(d // 2):
            a = i / theta ** (2 * k / d)
            R[2 * k:2 * k + 2, 2 * k:2 * k + 2] = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        ref.append(R @ v)
    assert close(rope(xq, pos), torch.stack(ref))
    q4, k4 = torch.tensor([[1, 2, -1, .5]]), torch.tensor([[.3, -1, 2, 1]])
    r4 = RotaryPositionalEmbedding(theta, 4, 16)
    dot = lambda i, j: (r4(q4, torch.tensor([i])) * r4(k4, torch.tensor([j]))).sum()
    assert abs(dot(2, 5) - 0.46945) < 1e-4 and abs(dot(4, 7) - 0.46945) < 1e-4

    # MHA / LM: causal prefix invariance
    lm = TransformerLM(vocab_size=11, context_length=8, d_model=8, num_layers=2, num_heads=2, d_ff=16, rope_theta=theta)
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[1, 2, 3, 9]])
    la, lb = lm(a), lm(b)
    assert la.shape == (1, 4, 11) and close(la[:, :3], lb[:, :3]) and not close(la[:, 3], lb[:, 3])
    assert sum(p.numel() for p in lm.parameters()) == param_formula(11, 8, 2, 16) == 1496
    assert param_formula(50257, 1600, 48, 4288) == 1_640_452_800
    lm(a).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in lm.parameters())
    print("all self-checks passed")
