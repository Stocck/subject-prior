from __future__ import annotations

import torch
import torch.nn as nn
from .norm import ChannelLayerNorm1d


class EnvelopeDetector(nn.Module):
    """Envelope Detector (ED-Block) from Petrosyan et al. (2021).

    Extracts amplitude envelopes of rhythmic neural signals via separable
    spatial and band-pass/low-pass temporal filtering.

    Parameters
    ----------
    n_channels : int
        Number of input sEEG/ECoG channels (L).
    n_branches : int
        Number of independent parallel branches / sources (M).
    n_h : int
        Kernel size for the band-pass temporal filter.
    k : int
        Kernel size for the low-pass temporal filter.
    n_e : int
        Output temporal length of envelopes.
    """

    def __init__(self, n_channels: int, n_branches: int, n_h: int = 31, k: int = 31, n_e: int = 100, *args, **kwargs):
        super().__init__()
        self.n_channels = n_channels
        self.n_branches = n_branches
        self.n_h = n_h
        self.k = k
        self.n_e = n_e

        # 1. Spatial unmixing filter: L channels -> M branches
        self.spatial = nn.Conv1d(n_channels, n_branches, kernel_size=1, bias=True)
        self.bn1 = ChannelLayerNorm1d(n_branches, elementwise_affine=False)

        # 2. Band-pass temporal filter (grouped depthwise conv)
        self.band_pass = nn.Conv1d(n_branches, n_branches, kernel_size=n_h, groups=n_branches, bias=False)
        self.bn2 = ChannelLayerNorm1d(n_branches, elementwise_affine=False)

        # 3. Low-pass temporal envelope filter (grouped depthwise conv)
        self.low_pass = nn.Conv1d(n_branches, n_branches, kernel_size=k, groups=n_branches, bias=True)

        self.rf = n_h + k + n_e - 2  # Receptive field length in samples

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input sEEG tensor [B, n_channels, T_in] where T_in >= rf.

        Returns
        -------
        torch.Tensor
            Extracted envelope tensor [B, n_branches, T_out].
        """
        v = self.bn1(self.spatial(x))        # Spatially unmixed [B, M, T_in]
        b = self.bn2(self.band_pass(v))      # Band-pass filtered [B, M, T_in - n_h + 1]
        r = torch.abs(b)                     # Full-wave rectifier (absolute value)
        e = self.low_pass(r)                 # Low-pass smoothed envelope [B, M, T_out]
        return e

    @torch.no_grad()
    def get_spatial_patterns(self, R_y: torch.Tensor) -> torch.Tensor:
        """Compute physiologically interpretable spatial topographies (g_m = R_y * w_m).

        According to Petrosyan et al. (2021) Eq. (5):
        g_m = Cov(Y_m) * w_m

        Parameters
        ----------
        R_y : torch.Tensor
            Branch-specific or global channel covariance matrix [M, L, L] or [L, L].

        Returns
        -------
        torch.Tensor
            Spatial pattern vectors g_m for each branch [M, L].
        """
        w = self.spatial.weight.squeeze(-1)  # [M, L]
        if R_y.ndim == 2:
            # Shared covariance matrix across branches [L, L]
            g = torch.matmul(w, R_y.T)       # [M, L]
        elif R_y.ndim == 3:
            # Branch-specific covariance matrices [M, L, L]
            g = torch.bmm(R_y, w.unsqueeze(-1)).squeeze(-1)  # [M, L]
        else:
            raise ValueError(f"Invalid R_y shape: {R_y.shape}")
        return g

    @torch.no_grad()
    def get_spectral_patterns(self, P_vv: torch.Tensor, n_fft: int = 512) -> torch.Tensor:
        """Compute power spectral density (PSD) patterns Q_m^*[k] = P_vv[k] * H_m^*[k].

        According to Petrosyan et al. (2021) Eq. (10):
        Q_m^*[k] = P_vv_m[k] * H_m^*[k]

        Parameters
        ----------
        P_vv : torch.Tensor
            PSD of spatially filtered data for each branch [M, n_fft // 2 + 1].
        n_fft : int
            FFT length for temporal filter frequency response.

        Returns
        -------
        torch.Tensor
            True PSD of task-related neural sources Q_m^*[k] [M, n_fft // 2 + 1].
        """
        # Band-pass filter weights for each branch: [M, 1, n_h] -> [M, n_h]
        h = self.band_pass.weight.squeeze(1)
        H = torch.fft.rfft(h, n=n_fft, dim=-1)  # Frequency transfer function [M, F]
        H_abs = torch.abs(H)

        Q_m = P_vv * H_abs
        return Q_m
