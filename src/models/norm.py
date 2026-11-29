import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta  = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for LayerNorm."""
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        out = self.gamma * x_hat + self.beta

        return out

    def __repr__(self):
        return f"LayerNorm(d_model={self.d_model}, eps={self.eps})"



class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for RMSNorm."""
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_hat = x / rms
        out = self.gamma * x_hat

        return out

    def __repr__(self):
        return f"RMSNorm(d_model={self.d_model}, eps={self.eps})"



def get_norm(norm_type: str, d_model: int, eps: float = 1e-6) -> nn.Module:
    """Returns the correct normalization module based on the config string."""
    norm_type = norm_type.lower().strip()
    if norm_type == "layernorm":
        return LayerNorm(d_model, eps)
    elif norm_type == "rmsnorm":
        return RMSNorm(d_model, eps)
    else:
        raise ValueError(
            f"Unknown norm_type='{norm_type}'. Choose from: 'layernorm', 'rmsnorm'"
        )


