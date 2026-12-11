from __future__ import annotations

import torch
import torch.nn as nn

from .norm import ChannelLayerNorm1d


class CausalConv1d(nn.Module):
    """Causal 1D Convolutional Layer that prevents future time leakage."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1, **kwargs):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation,
            **kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]  # Crop right side to maintain strict causality
        return out


class CausalTemporalBlock(nn.Module):
    """Causal Temporal Network (Causal Conv / Causal LSTM) for sequence modeling.

    Parameters
    ----------
    in_channels : int
        Number of input feature channels (M branches from ED-Block).
    hidden_channels : int
        Number of hidden channels/features.
    num_layers : int
        Number of causal layers or LSTM steps.
    use_lstm : bool
        If True, uses a causal unidirectional LSTM layer; if False, uses Causal Conv1D stack.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 128, num_layers: int = 2, use_lstm: bool = False):
        super().__init__()
        self.use_lstm = use_lstm

        if use_lstm:
            self.lstm = nn.LSTM(
                input_size=in_channels,
                hidden_size=hidden_channels,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=False,  # Strict causality (unidirectional)
            )
            self.proj = nn.Linear(hidden_channels, hidden_channels)
        else:
            layers = []
            curr_channels = in_channels
            for i in range(num_layers):
                dilation = 2 ** i
                layers.extend([
                    CausalConv1d(curr_channels, hidden_channels, kernel_size=3, dilation=dilation),
                    ChannelLayerNorm1d(hidden_channels),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                ])
                curr_channels = hidden_channels
            self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input envelope features [B, in_channels, T].

        Returns
        -------
        torch.Tensor
            Temporal features [B, hidden_channels, T].
        """
        if self.use_lstm:
            # Transpose to [B, T, C] for PyTorch LSTM
            x_t = x.transpose(1, 2)
            out_t, _ = self.lstm(x_t)  # [B, T, hidden_channels]
            out_t = self.proj(out_t)
            out = out_t.transpose(1, 2)  # [B, hidden_channels, T]
        else:
            out = self.net(x)
        return out
