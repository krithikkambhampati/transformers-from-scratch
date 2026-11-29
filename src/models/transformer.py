"""
Sequence-to-Sequence Transformer architecture (C1-C5).
"""

import math
import torch
import torch.nn as nn

from src.models.attention import get_attention, MultiHeadAttention
from src.models.norm import get_norm
from src.models.positional import SinusoidalPositionalEncoding, RotaryPositionalEncoding
from src.models.blt import LocalEncoder, LocalDecoder, BYTE_VOCAB_SIZE, PATCH_SIZE


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Creates a lower-triangular causal attention mask of shape (1, 1, seq_len, seq_len)."""
    return torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)


def make_pad_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Creates a padding mask of shape (batch, 1, 1, seq_len) where non-pad positions are True."""
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


class FFN(nn.Module):
    """Position-wise Feed-Forward Network: Linear -> GELU -> Dropout -> Linear -> Dropout."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Transformer Encoder Layer."""

    def __init__(self, d_model: int, attn: nn.Module, norm_type: str, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = get_norm(norm_type, d_model)
        self.norm2 = get_norm(norm_type, d_model)
        self.attn = attn
        self.ffn = FFN(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        n = self.norm1(x)
        x = x + self.attn(n, n, n, mask)
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderLayer(nn.Module):
    """Transformer Decoder Layer."""

    def __init__(
        self,
        d_model: int,
        self_attn: nn.Module,
        cross_attn: nn.Module,
        norm_type: str,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = get_norm(norm_type, d_model)
        self.norm2 = get_norm(norm_type, d_model)
        self.norm3 = get_norm(norm_type, d_model)
        self.self_attn = self_attn
        self.cross_attn = cross_attn
        self.ffn = FFN(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor = None,
        src_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        n = self.norm1(x)
        x = x + self.self_attn(n, n, n, tgt_mask)
        n = self.norm2(x)
        x = x + self.cross_attn(n, enc_output, enc_output, src_mask)
        x = x + self.ffn(self.norm3(x))
        return x


class Seq2SeqTransformer(nn.Module):
    """Encoder-Decoder Transformer."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_kv_heads: int = None,
        n_enc_layers: int = 4,
        n_dec_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 2700,
        pe_type: str = "sinusoidal",
        attn_type: str = "mha",
        norm_type: str = "layernorm",
        use_blt: bool = False,
        blt_n_layers: int = 1,
        blt_patch_size: int = PATCH_SIZE,
        src_pad_idx: int = 0,
        tgt_pad_idx: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_blt = use_blt
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx

        # RoPE vs Sinusoidal Positional Encoding
        if pe_type == "rope":
            self._rope = RotaryPositionalEncoding(d_model // n_heads, max_seq_len)
            self._pe = None
        else:
            self._rope = None
            self._pe = SinusoidalPositionalEncoding(d_model, max_seq_len, dropout)

        def make_self_attn():
            return get_attention(attn_type, d_model, n_heads, n_kv_heads, dropout, rope=self._rope)

        def make_cross_attn():
            return get_attention(attn_type, d_model, n_heads, n_kv_heads, dropout, rope=self._rope)

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, make_self_attn(), norm_type, d_ff, dropout)
            for _ in range(n_enc_layers)
        ])
        self.encoder_norm = get_norm(norm_type, d_model)

        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, make_self_attn(), make_cross_attn(), norm_type, d_ff, dropout)
            for _ in range(n_dec_layers)
        ])
        self.decoder_norm = get_norm(norm_type, d_model)

        if use_blt:
            self.local_enc = LocalEncoder(d_model, n_heads, blt_n_layers, blt_patch_size, d_ff, dropout)
            self.tgt_local_enc = LocalEncoder(d_model, n_heads, blt_n_layers, blt_patch_size, d_ff, dropout)
            self.local_dec = LocalDecoder(d_model, n_heads, blt_n_layers, blt_patch_size, d_ff, dropout)
            self.global_bos_patch = nn.Parameter(torch.zeros(1, 1, d_model))
        else:
            self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=src_pad_idx)
            self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=tgt_pad_idx)
            self.output_proj = nn.Linear(d_model, tgt_vocab_size, bias=False)

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

        if not use_blt:
            self.output_proj.weight = self.tgt_embed.weight  # Weight tying

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=self.d_model ** -0.5)
                if m.padding_idx is not None:
                    nn.init.constant_(m.weight[m.padding_idx], 0.0)

    def _apply_pe(self, x: torch.Tensor) -> torch.Tensor:
        if self._pe is not None:
            return self._pe(x)
        return self.dropout(x)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.local_enc(src) if self.use_blt else self._apply_pe(self.src_embed(src) * math.sqrt(self.d_model))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.encoder_norm(x)

    def decode(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor = None,
        src_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.use_blt:
            patches = self.tgt_local_enc(tgt)
            batch = patches.size(0)
            bos = self.global_bos_patch.expand(batch, 1, -1)
            x = torch.cat([bos, patches[:, :-1, :]], dim=1)
        else:
            x = self._apply_pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))
            
        for layer in self.decoder_layers:
            x = layer(x, enc_output, tgt_mask, src_mask)
        return self.decoder_norm(x)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        if src_mask is None:
            if self.use_blt:
                byte_mask = (src != self.src_pad_idx)
                batch, seq_bytes = src.shape
                n_patches = seq_bytes // self.local_enc.patch_size
                patch_mask = byte_mask.view(batch, n_patches, self.local_enc.patch_size).any(dim=2)
                src_mask = patch_mask.unsqueeze(1).unsqueeze(2)
            else:
                src_mask = make_pad_mask(src, self.src_pad_idx)

        enc_output = self.encode(src, src_mask)

        if tgt_mask is None:
            if self.use_blt:
                n_tgt_patches = tgt.size(1) // self.local_dec.patch_size
                tgt_mask = make_causal_mask(n_tgt_patches, src.device)
            else:
                tgt_mask = make_causal_mask(tgt.size(1), src.device) & make_pad_mask(tgt, self.tgt_pad_idx)

        dec_output = self.decode(tgt, enc_output, tgt_mask, src_mask)
        return self.local_dec(dec_output, tgt) if self.use_blt else self.output_proj(dec_output)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


CONFIG_MAP = {
    "C1": dict(pe_type="sinusoidal", attn_type="mha", norm_type="layernorm", use_blt=False),
    "C2": dict(pe_type="rope",       attn_type="mha", norm_type="layernorm", use_blt=False),
    "C3": dict(pe_type="sinusoidal", attn_type="gqa", norm_type="layernorm", use_blt=False),
    "C4": dict(pe_type="sinusoidal", attn_type="mha", norm_type="rmsnorm",   use_blt=False),
    "C5": dict(pe_type="sinusoidal", attn_type="mha", norm_type="layernorm", use_blt=True),
}


def build_model(
    config: str,
    src_vocab_size: int,
    tgt_vocab_size: int,
    d_model: int = 256,
    n_heads: int = 8,
    n_kv_heads: int = 4,
    n_enc_layers: int = 4,
    n_dec_layers: int = 4,
    d_ff: int = 1024,
    dropout: float = 0.1,
    max_seq_len: int = 2700,
    src_pad_idx: int = 0,
    tgt_pad_idx: int = 0,
    blt_n_layers: int = 1,
    blt_patch_size: int = PATCH_SIZE,
) -> Seq2SeqTransformer:
    """Builds Seq2SeqTransformer for config C1-C5."""
    if config not in CONFIG_MAP:
        raise ValueError(f"Unknown config '{config}'. Choose from: {list(CONFIG_MAP)}")
    return Seq2SeqTransformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_enc_layers=n_enc_layers,
        n_dec_layers=n_dec_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_seq_len=max_seq_len,
        src_pad_idx=src_pad_idx,
        tgt_pad_idx=tgt_pad_idx,
        blt_n_layers=blt_n_layers,
        blt_patch_size=blt_patch_size,
        **CONFIG_MAP[config],
    )
