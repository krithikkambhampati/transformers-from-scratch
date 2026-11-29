import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.positional import RotaryPositionalEncoding


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor = None,
    dropout: nn.Dropout = None,
) -> torch.Tensor:
    """Computes scaled dot-product attention."""
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        while mask.dim() < scores.dim():
            mask = mask.unsqueeze(1)
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn_w = F.softmax(scores, dim=-1)
    attn_w = torch.nan_to_num(attn_w, nan=0.0)  # handle all-masked rows

    if dropout is not None:
        attn_w = dropout(attn_w)

    return torch.matmul(attn_w, v), attn_w


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention (MHA)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1,
                 rope: RotaryPositionalEncoding = None):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.rope    = rope

        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(p=dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq, d_model) -> (batch, n_heads, seq, d_head)
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, n_heads, seq, d_head) -> (batch, seq, d_model)
        batch, _, seq_len, _ = x.shape 
        return x.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """Forward pass for MHA."""
        q = self._split_heads(self.W_q(query))
        k = self._split_heads(self.W_k(key))
        v = self._split_heads(self.W_v(value))

        if self.rope is not None:
            q, k = self.rope.apply_rope(q, k)

        attn_output, _ = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.attn_dropout)
        return self.W_o(self._merge_heads(attn_output))

    def __repr__(self):
        pe_str = "RoPE" if self.rope is not None else "None"
        return f"MultiHeadAttention(d_model={self.d_model}, n_heads={self.n_heads}, d_head={self.d_head}, pe={pe_str})"


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA)."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 dropout: float = 0.1, rope: RotaryPositionalEncoding = None):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        assert n_heads % n_kv_heads == 0, f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"

        self.d_model    = d_model
        self.n_heads    = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_groups   = n_heads // n_kv_heads
        self.d_head     = d_model // n_heads
        self.rope       = rope

        self.W_q = nn.Linear(d_model, n_heads    * self.d_head, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(p=dropout)

    def _split_heads(self, x: torch.Tensor, n_h: int) -> torch.Tensor:
        # (batch, seq, n_h * d_head) → (batch, n_h, seq, d_head)
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, n_h, self.d_head).transpose(1, 2)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """Forward pass for GQA."""
        batch = query.size(0)

        q = self._split_heads(self.W_q(query), self.n_heads)
        k = self._split_heads(self.W_k(key),   self.n_kv_heads)
        v = self._split_heads(self.W_v(value), self.n_kv_heads)

        if self.rope is not None:
            q, k = self.rope.apply_rope(q, k)

        seq_len_q = q.size(2)
        
        q = q.view(batch, self.n_kv_heads, self.n_groups, seq_len_q, self.d_head)
        k = k.unsqueeze(2)
        v = v.unsqueeze(2)

        attn_output, _ = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.attn_dropout)

        attn_output = attn_output.contiguous().view(batch, -1, seq_len_q, self.d_head)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len_q, self.d_model)
        return self.W_o(attn_output)

    def __repr__(self):
        return (f"GroupedQueryAttention(d_model={self.d_model}, "
                f"n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}, n_groups={self.n_groups})")


def get_attention(
    attn_type:  str,
    d_model:    int,
    n_heads:    int,
    n_kv_heads: int = None,
    dropout:    float = 0.1,
    rope:       RotaryPositionalEncoding = None,
) -> nn.Module:
    """Factory: returns MHA or GQA based on attn_type."""
    attn_type = attn_type.lower().strip()
    if attn_type == "mha":
        return MultiHeadAttention(d_model, n_heads, dropout, rope)
    elif attn_type == "gqa":
        if n_kv_heads is None:
            raise ValueError("n_kv_heads must be provided for GQA")
        return GroupedQueryAttention(d_model, n_heads, n_kv_heads, dropout, rope)
    else:
        raise ValueError(f"Unknown attn_type='{attn_type}'. Choose from: 'mha', 'gqa'")
