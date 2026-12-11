from __future__ import annotations

import torch
import torch.nn as nn


class ChannelLayerNorm1d(nn.Module):
    """LayerNorm over channels independently at each time step for [B, C, T] tensors."""

    def __init__(self, channels: int, *, eps: float = 1e-5, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, C, T], got shape {tuple(x.shape)}")
        return self.norm(x.transpose(1, 2)).transpose(1, 2)
