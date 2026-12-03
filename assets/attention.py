"""Educational multi-head causal attention. Requires Python and PyTorch.

Run: python attention.py
No model or dataset download is required.
"""
import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads, dropout=0.1):
        super().__init__()
        if min(d_in, d_out, context_length, num_heads) <= 0:
            raise ValueError("Dimensions and head count must be positive")
        if d_out % num_heads:
            raise ValueError("d_out must be divisible by num_heads")
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length,
                                  dtype=torch.bool), diagonal=1),
        )

    def forward(self, x):
        B, T, _ = x.shape
        if T == 0 or T > self.mask.shape[0]:
            raise ValueError("Sequence length must be within the context window")

        # 1. Project inputs: [B, T, d_in] -> [B, T, d_out]
        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)

        # 2. Split heads and transpose: [B, H, T, head_dim]
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Scale scores: [B, H, T, T]
        scores = (Q @ K.transpose(-2, -1)) / self.head_dim ** 0.5

        # 4. Hide future positions BEFORE normalization
        scores = scores.masked_fill(self.mask[:T, :T], -torch.inf)

        # 5. Normalize over keys, then apply training-time dropout
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # 6. Aggregate values: [B, H, T, head_dim]
        context = weights @ V

        # 7. Concatenate heads: [B, T, d_out]
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_out)

        # 8. Mix information across heads
        return self.out_proj(context)


def run_checks():
    torch.manual_seed(123)
    x = torch.randn(2, 6, 768)
    attention = MultiHeadAttention(768, 768, 1024, 12, dropout=0.1)
    attention.eval()  # Disable dropout for deterministic comparisons
    with torch.no_grad():
        output = attention(x)
        assert output.shape == (2, 6, 768)

        # Changing future inputs must leave earlier outputs unchanged.
        changed = x.clone()
        changed[:, 3:, :] = torch.randn_like(changed[:, 3:, :]) * 10
        torch.testing.assert_close(output[:, :3], attention(changed)[:, :3])

        # Compare against PyTorch's reference attention operation.
        B, T, _ = x.shape
        def split(projected):
            return projected.view(B, T, attention.num_heads,
                                  attention.head_dim).transpose(1, 2)
        Q = split(attention.W_query(x))
        K = split(attention.W_key(x))
        V = split(attention.W_value(x))
        reference = F.scaled_dot_product_attention(
            Q, K, V, dropout_p=0.0, is_causal=True
        )
        reference = reference.transpose(1, 2).contiguous().view(B, T, 768)
        reference = attention.out_proj(reference)
        torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-4)

    print("Output:", output.shape)
    print("Passed: output shape, future-token isolation, PyTorch reference")


if __name__ == "__main__":
    run_checks()
