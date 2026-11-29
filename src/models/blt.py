import math
import torch
import torch.nn as nn

from src.models.attention import MultiHeadAttention
from src.models.norm import LayerNorm
from src.models.positional import SinusoidalPositionalEncoding


BYTE_VOCAB_SIZE = 259
PATCH_SIZE      = 4
PAD_BYTE_ID     = 256
BOS_BYTE_ID     = 257
EOS_BYTE_ID     = 258


# ──────────────────────────────────────────────────────────────────────
# Shared building blocks
# ──────────────────────────────────────────────────────────────────────

class _FFN(nn.Module):
    """Linear -> ReLU -> Linear."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class _SelfAttnBlock(nn.Module):
    """Pre-LN self-attention + FFN."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.attn  = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn   = _FFN(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        n = self.norm1(x)
        x = x + self.attn(n, n, n, mask)
        x = x + self.ffn(self.norm2(x))
        return x


class _CrossAttnBlock(nn.Module):
    """Pre-LN cross-attention + FFN. Query=bytes, Key/Value=patches."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q  = LayerNorm(d_model)
        self.norm_kv = LayerNorm(d_model)
        self.norm2   = LayerNorm(d_model)
        self.cross   = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn     = _FFN(d_model, d_ff, dropout)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        nkv = self.norm_kv(context)
        x = query + self.cross(self.norm_q(query), nkv, nkv)
        x = x + self.ffn(self.norm2(x))
        return x


# ──────────────────────────────────────────────────────────────────────
# Local Encoder  (bytes -> patch representations)
# ──────────────────────────────────────────────────────────────────────

class LocalEncoder(nn.Module):
    """BLT Local Encoder.

    Groups byte embeddings into non-overlapping patches of fixed size `patch_size`,
    processes each patch independently through self-attention layers, and pools
    them into a single vector per patch.
    """

    def __init__(self, d_model: int, n_heads: int, n_layers: int,
                 patch_size: int = PATCH_SIZE, d_ff: int = None,
                 dropout: float = 0.1):
        super().__init__()
        self.patch_size = patch_size
        d_ff = d_ff or 4 * d_model

        self.byte_embed = nn.Embedding(BYTE_VOCAB_SIZE, d_model,
                                       padding_idx=PAD_BYTE_ID)
        self.pe    = SinusoidalPositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList(
            [_SelfAttnBlock(d_model, n_heads, d_ff, dropout)
             for _ in range(n_layers)]
        )
        self.norm = LayerNorm(d_model)

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass for LocalEncoder.

        Args:
            byte_ids: (batch, seq_bytes) where seq_bytes is divisible by patch_size.
        Returns:
            (batch, n_patches, d_model) patch representations.
        """
        batch, seq_bytes = byte_ids.shape
        assert seq_bytes % self.patch_size == 0, \
            f"seq_bytes={seq_bytes} not divisible by patch_size={self.patch_size}"
        n_patches = seq_bytes // self.patch_size

        x = self.pe(self.byte_embed(byte_ids))
        x = x.view(batch * n_patches, self.patch_size, -1)

        # Local padding mask for self-attention
        pad_mask = (byte_ids != PAD_BYTE_ID).view(
            batch * n_patches, 1, 1, self.patch_size)

        # Prevent NaN for completely padded patches
        all_pad = ~pad_mask.any(dim=-1, keepdim=True)
        pad_mask = pad_mask | all_pad

        for layer in self.layers:
            x = layer(x, mask=pad_mask)

        x = self.norm(x)

        # Masked mean pooling over the patch
        mask = (byte_ids != PAD_BYTE_ID).view(
            batch * n_patches, self.patch_size, 1).float()
        x_sum = (x * mask).sum(dim=1)
        x_len = mask.sum(dim=1).clamp(min=1.0)
        x = x_sum / x_len
        return x.view(batch, n_patches, -1)


# ──────────────────────────────────────────────────────────────────────
# Local Decoder  (patch representations -> byte logits)
# ──────────────────────────────────────────────────────────────────────

class _LocalDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 dropout: float = 0.1):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.self_attn  = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = _FFN(d_model, d_ff, dropout)

    def forward(self, x, patch_repr, self_mask, cross_mask):
        n = self.norm1(x)
        x = x + self.self_attn(n, n, n, self_mask)
        n = self.norm2(x)
        x = x + self.cross_attn(n, patch_repr, patch_repr, cross_mask)
        x = x + self.ffn(self.norm3(x))
        return x


class LocalDecoder(nn.Module):
    """BLT Local Decoder.

    Cross-attends from target byte queries into global patch representations,
    producing next-byte distribution logits over the 259-byte vocabulary.
    """

    def __init__(self, d_model: int, n_heads: int, n_layers: int,
                 patch_size: int = PATCH_SIZE, d_ff: int = None,
                 dropout: float = 0.1):
        super().__init__()
        self.patch_size = patch_size
        d_ff = d_ff or 4 * d_model

        self.byte_embed  = nn.Embedding(BYTE_VOCAB_SIZE, d_model,
                                        padding_idx=PAD_BYTE_ID)
        self.pe          = SinusoidalPositionalEncoding(d_model, dropout=dropout)
        self.layers      = nn.ModuleList(
            [_LocalDecoderBlock(d_model, n_heads, d_ff, dropout)
             for _ in range(n_layers)]
        )
        self.norm        = LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, BYTE_VOCAB_SIZE)

    def forward(self, patch_repr: torch.Tensor,
                tgt_byte_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass for LocalDecoder.

        Args:
            patch_repr:   (batch, n_patches, d_model)
            tgt_byte_ids: (batch, seq_bytes)
        Returns:
            logits (batch, seq_bytes, BYTE_VOCAB_SIZE)
        """
        batch, seq_bytes = tgt_byte_ids.shape
        n_patches = patch_repr.size(1)
        device = tgt_byte_ids.device

        from src.models.transformer import make_causal_mask
        self_mask = make_causal_mask(seq_bytes, device)
        pad_mask = (tgt_byte_ids != PAD_BYTE_ID).unsqueeze(1).unsqueeze(2)
        self_mask = self_mask & pad_mask
        all_pad = ~self_mask.any(dim=-1, keepdim=True)
        self_mask = self_mask | all_pad

        # Cross-attention mask: byte i can attend to patches 0..(i // patch_size)
        cross_mask = torch.zeros(seq_bytes, n_patches,
                                 dtype=torch.bool, device=device)
        for i in range(seq_bytes):
            allowed = min(n_patches, (i // self.patch_size) + 1)
            cross_mask[i, :allowed] = True
        cross_mask = cross_mask.unsqueeze(0).unsqueeze(0)

        x = self.pe(self.byte_embed(tgt_byte_ids))
        for layer in self.layers:
            x = layer(x, patch_repr, self_mask, cross_mask)
        return self.output_proj(self.norm(x))


# ──────────────────────────────────────────────────────────────────────
# Utility functions
# ──────────────────────────────────────────────────────────────────────

def binary_string_to_bytes(binary_str: str, bits_per_byte: int = 8) -> list:
    """Groups a binary string into byte values."""
    remainder = len(binary_str) % bits_per_byte
    if remainder:
        binary_str = binary_str + "0" * (bits_per_byte - remainder)
    byte_ids = []
    for i in range(0, len(binary_str), bits_per_byte):
        chunk = binary_str[i:i + bits_per_byte]
        byte_ids.append(int(chunk, 2))
    return byte_ids


def bytes_to_binary_string(byte_ids: list, bits_per_byte: int = 8) -> str:
    """Converts byte ids back to a binary string."""
    fmt = f"0{bits_per_byte}b"
    return "".join(format(b, fmt) for b in byte_ids if 0 <= b <= 255)


def text_to_bytes(text: str) -> list:
    """Converts a string to UTF-8 byte ids."""
    return list(text.encode("utf-8"))


def bytes_to_text(byte_ids: list) -> str:
    """Converts byte ids back to a string (filtering out special tokens)."""
    raw = bytes(b for b in byte_ids if 0 <= b <= 255)
    return raw.decode("utf-8", errors="replace")
