import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)


        # Position indices
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to token embeddings."""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

    def __repr__(self):
        return (f"SinusoidalPositionalEncoding("
                f"d_model={self.d_model}, "
                f"max_seq_len={self.pe.size(1)})")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    return torch.cat([-x2, x1], dim=-1)


class RotaryPositionalEncoding(nn.Module):
    """Rotary Positional Encoding (RoPE)."""

    def __init__(self, d_head: int, max_seq_len: int = 5000):
        super().__init__()
        self.d_head = d_head

        theta = 1.0 / (
            10000.0 ** (torch.arange(0, d_head, 2).float() / d_head)
        )

        positions = torch.arange(max_seq_len).float()
        angles = torch.outer(positions, theta)
        angles = torch.cat([angles, angles], dim=-1)

        self.register_buffer('cos_table', angles.cos())
        self.register_buffer('sin_table', angles.sin())

    def apply_rope(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        """Apply rotary positional encoding to query and key tensors."""
        seq_len_q = q.shape[2]
        seq_len_k = k.shape[2]

        cos_q = self.cos_table[:seq_len_q, :].unsqueeze(0).unsqueeze(0)
        sin_q = self.sin_table[:seq_len_q, :].unsqueeze(0).unsqueeze(0)
        
        cos_k = self.cos_table[:seq_len_k, :].unsqueeze(0).unsqueeze(0)
        sin_k = self.sin_table[:seq_len_k, :].unsqueeze(0).unsqueeze(0)

        q_rot = q * cos_q + _rotate_half(q) * sin_q
        k_rot = k * cos_k + _rotate_half(k) * sin_k

        return q_rot, k_rot

    def __repr__(self):
        return (f"RotaryPositionalEncoding("
                f"d_head={self.d_head}, "
                f"max_seq_len={self.cos_table.size(0)})")


def get_positional_encoding(
    pe_type: str,
    d_model: int,
    max_seq_len: int = 5000,
    dropout: float = 0.1,
    d_head: int = None,
) -> nn.Module:
    """Returns the correct positional encoding module for a given config."""
    pe_type = pe_type.lower().strip()
    if pe_type == "sinusoidal":
        return SinusoidalPositionalEncoding(d_model, max_seq_len, dropout)
    elif pe_type == "rope":
        if d_head is None:
            raise ValueError("d_head must be provided when pe_type='rope'")
        return RotaryPositionalEncoding(d_head, max_seq_len)
    else:
        raise ValueError(
            f"Unknown pe_type='{pe_type}'. Choose from: 'sinusoidal', 'rope'"
        )

  