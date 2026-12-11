from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Optional

from .ed_block import EnvelopeDetector
from .causal_temporal import CausalTemporalBlock
from .heads import SpeechParameterHead, ClassifierHead


class InterpretableSEEGDecoder(nn.Module):
    """Interpretable sEEG Speech Decoder architecture:

        sEEG [B, L, T] ---> ED-Block ---> Causal Temporal ---> NN_1 (Acoustic Regressor)
                                                      ---> NN_2 (Word Classifier)

    Combines:
    1. Petrosyan et al. (2021) ED-Block for physiological spatial/spectral interpretability.
    2. Causal Temporal Block (Causal Conv1D / LSTM) for past-context sequence decoding.
       Note: the default iEEG preprocessing uses zero-phase filtering/Hilbert envelopes,
       so the complete pipeline is offline and is not end-to-end real-time causal.
    3. Chen et al. (2024) Speech Parameter Head (18 params) + Word Classification Head.

    Parameters
    ----------
    n_channels : int
        Number of sEEG/ECoG channels (L).
    n_branches : int
        Number of parallel branches in ED-Block (M).
    n_h : int
        Kernel size of band-pass temporal filter.
    k : int
        Kernel size of low-pass temporal filter.
    temporal_hidden : int
        Hidden dimension of Causal Temporal Block.
    num_speech_params : int
        Number of acoustic speech parameters for NN_1 (default 18).
    num_classes : int
        Number of classification categories for NN_2 (default 140).
    use_lstm : bool
        If True, uses Causal LSTM in temporal block instead of Causal Conv1D.
    """

    def __init__(
        self,
        n_channels: int,
        n_branches: int = 16,
        n_h: int = 31,
        k: int = 31,
        n_e: int = 100,
        temporal_hidden: int = 128,
        num_speech_params: int = 18,
        num_classes: int = 140,
        use_lstm: bool = False,
    ):
        super().__init__()

        # 1. ED-Block (Envelope Detector)
        self.ed_block = EnvelopeDetector(
            n_channels=n_channels,
            n_branches=n_branches,
            n_h=n_h,
            k=k,
            n_e=n_e,
        )

        # 2. Causal Temporal Block
        self.temporal_block = CausalTemporalBlock(
            in_channels=n_branches,
            hidden_channels=temporal_hidden,
            num_layers=2,
            use_lstm=use_lstm,
        )

        # 3. Heads
        self.speech_head = SpeechParameterHead(in_channels=temporal_hidden, num_params=num_speech_params)
        self.classifier_head = ClassifierHead(in_channels=temporal_hidden, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input sEEG tensor [B, n_channels, T_in].

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary with keys:
            - 'envelopes': ED-block envelopes [B, n_branches, T_env]
            - 'temporal_features': Causal features [B, temporal_hidden, T_env]
            - 'speech_params': Decoded 18 speech parameters [B, 18, T_env]
            - 'class_logits': Word classification logits [B, num_classes]
        """
        envelopes = self.ed_block(x)                    # [B, M, T_env]
        temp_feats = self.temporal_block(envelopes)    # [B, hidden, T_env]

        speech_params = self.speech_head(temp_feats)   # [B, 18, T_env]
        class_logits = self.classifier_head(temp_feats)# [B, num_classes]

        return {
            "envelopes": envelopes,
            "temporal_features": temp_feats,
            "speech_params": speech_params,
            "class_logits": class_logits,
        }

    @torch.no_grad()
    def interpret(self, R_y: torch.Tensor, P_vv: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Extract physiologically interpretable spatial and spectral patterns.

        Parameters
        ----------
        R_y : torch.Tensor
            Covariance matrix of temporally filtered sEEG data [L, L] or [M, L, L].
        P_vv : torch.Tensor, optional
            PSD of spatially filtered data for each branch [M, F].

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing:
            - 'spatial_patterns': Cortical topographies g_m [M, L]
            - 'spectral_patterns': Source PSDs Q_m [M, F] (if P_vv provided)
        """
        g_m = self.ed_block.get_spatial_patterns(R_y)
        res = {"spatial_patterns": g_m}

        if P_vv is not None:
            Q_m = self.ed_block.get_spectral_patterns(P_vv)
            res["spectral_patterns"] = Q_m

        return res
