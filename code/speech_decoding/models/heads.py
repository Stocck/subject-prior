from __future__ import annotations

import torch
import torch.nn as nn

from .causal_temporal import CausalConv1d
from .norm import ChannelLayerNorm1d


class SpeechParameterHead(nn.Module):
    """NN_1 Head: Decodes 18 constrained acoustic proxy parameters from sEEG features.

    Parameters
    ----------
    in_channels : int
        Feature channels from temporal block.
    num_params : int
        Number of output acoustic parameters (default 18 per frame as in Chen et al. 2024).
    """

    def __init__(self, in_channels: int, num_params: int = 18):
        super().__init__()
        self.num_params = num_params
        self.net = nn.Sequential(
            CausalConv1d(in_channels, in_channels, kernel_size=3),
            ChannelLayerNorm1d(in_channels),
            nn.ReLU(),
            nn.Conv1d(in_channels, num_params, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return 18 constrained acoustic parameters [B, 18, T]."""
        raw = self.net(x)
        if self.num_params != 18:
            return raw

        f0 = 60.0 + 340.0 * torch.sigmoid(raw[:, 0:1, :])
        formant_freqs = 100.0 + 7400.0 * torch.sigmoid(raw[:, 1:7, :])
        formant_amps = torch.nn.functional.softplus(raw[:, 7:13, :])
        f_unvoice = 500.0 + 7000.0 * torch.sigmoid(raw[:, 13:14, :])
        b_unvoice = 2000.0 + 4000.0 * torch.sigmoid(raw[:, 14:15, :])
        a_unvoice = torch.nn.functional.softplus(raw[:, 15:16, :])
        alpha = torch.sigmoid(raw[:, 16:17, :])
        loudness = torch.nn.functional.softplus(raw[:, 17:18, :])
        return torch.cat(
            [f0, formant_freqs, formant_amps, f_unvoice, b_unvoice, a_unvoice, alpha, loudness],
            dim=1,
        )


class ClassifierHead(nn.Module):
    """NN_2 Head: Word / Phoneme Classifier for discrete speech events.

    Parameters
    ----------
    in_channels : int
        Feature channels from temporal block.
    num_classes : int
        Number of vocabulary classes (e.g. 140 for Single Word Production Dutch).
    pooling : str
        Global temporal pooling method: 'mean', 'max', or 'last'.
    """

    def __init__(self, in_channels: int, num_classes: int = 140, pooling: str = "mean"):
        super().__init__()
        self.num_classes = num_classes
        self.pooling = pooling

        self.classifier = nn.Sequential(
            nn.Linear(in_channels, in_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Temporal features [B, in_channels, T].

        Returns
        -------
        torch.Tensor
            Class logits [B, num_classes].
        """
        if self.pooling == "mean":
            feat = x.mean(dim=-1)      # [B, in_channels]
        elif self.pooling == "max":
            feat = x.max(dim=-1).values
        elif self.pooling == "last":
            feat = x[:, :, -1]
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling}")

        return self.classifier(feat)
