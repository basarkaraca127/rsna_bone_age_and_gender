import torch
from torch import nn


class DualSlopedReLU(nn.Module):
    """a*x for x >= 0, b*x for x < 0 with learnable a and b."""

    def __init__(self, alpha: float = 1.0, beta: float = 0.1):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha), dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(float(beta), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x >= 0, self.alpha * x, self.beta * x)

    def extra_repr(self) -> str:
        return f"alpha={self.alpha.item():.4f}, beta={self.beta.item():.4f}"
