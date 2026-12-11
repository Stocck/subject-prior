"""Audio preprocessing module for Log-Mel Spectrogram extraction & acoustic target generation.

Provides Log-Mel Spectrogram transformation, dynamic range compression,
and audio envelope extraction matching the sEEG timeframe.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T


class LogMelSpectrogram(nn.Module):
    """Compute Log-Mel Spectrogram from raw audio waveforms.

    Parameters
    ----------
    sample_rate : int
        Audio sampling rate in Hz (e.g., 48000 or 16000).
    n_fft : int
        FFT window size.
    hop_length : int
        Number of audio samples between successive frames.
    n_mels : int
        Number of Mel frequency bands (e.g., 80 or 128).
    f_min : float
        Minimum frequency in Hz.
    f_max : Optional[float]
        Maximum frequency in Hz (default: sample_rate / 2).
    eps : float
        Small offset for logarithm calculation log(Mel + eps).
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        n_fft: int = 2048,
        hop_length: int = 480,  # 48000 / 480 = 100 Hz frame rate!
        n_mels: int = 80,
        f_min: float = 80.0,
        f_max: Optional[float] = 7600.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.eps = eps

        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max if f_max is not None else sample_rate / 2.0,
            power=2.0,
        )

    @property
    def frame_rate(self) -> float:
        """Frame rate of the computed spectrogram in Hz."""
        return self.sample_rate / self.hop_length

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute log-mel spectrogram.

        Parameters
        ----------
        waveform : torch.Tensor
            Audio waveform tensor of shape (..., T_samples).

        Returns
        -------
        torch.Tensor
            Log-Mel Spectrogram tensor of shape (..., n_mels, T_frames).
        """
        mel_spec = self.mel_transform(waveform)
        log_mel = torch.log(torch.clamp(mel_spec, min=self.eps))
        return log_mel


def extract_audio_rms_envelope(
    waveform: torch.Tensor,
    hop_length: int = 480,
    frame_length: int = 960,
) -> torch.Tensor:
    """Extract Root Mean Square (RMS) energy envelope of audio waveform.

    Parameters
    ----------
    waveform : torch.Tensor
        1D or 2D audio waveform [C, T] or [T].
    hop_length : int
        Hop step size.
    frame_length : int
        Frame size for RMS computation.

    Returns
    -------
    torch.Tensor
        RMS energy envelope [T_frames].
    """
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    # Pad waveform
    pad_len = frame_length // 2
    padded = torch.nn.functional.pad(waveform, (pad_len, pad_len), mode='reflect')

    # Unfold into frames
    unfolded = padded.unfold(dimension=-1, size=frame_length, step=hop_length)
    rms = torch.sqrt(torch.mean(unfolded ** 2, dim=-1) + 1e-8)
    return rms.squeeze(0)


class AudioPreprocessor:
    """Full Audio preprocessor for turning raw audio into Log-Mel Spectrograms
    and acoustic target features matching the sEEG target rate.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        target_frame_rate: float = 100.0,
        n_mels: int = 80,
        normalize_mel: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self.hop_length = int(round(sample_rate / target_frame_rate))
        self.log_mel_transform = LogMelSpectrogram(
            sample_rate=sample_rate,
            hop_length=self.hop_length,
            n_mels=n_mels,
        )
        self.normalize_mel = normalize_mel

    def __call__(self, audio_raw: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Process raw audio waveform into Log-Mel Spectrogram [n_mels, T_frames]."""
        if isinstance(audio_raw, np.ndarray):
            audio_tensor = torch.from_numpy(audio_raw).float()
        else:
            audio_tensor = audio_raw.float()

        if audio_tensor.ndim == 2:
            # Average stereo to mono if multi-channel
            audio_tensor = audio_tensor.mean(dim=0)

        log_mel = self.log_mel_transform(audio_tensor)

        if self.normalize_mel:
            mean = log_mel.mean(dim=-1, keepdim=True)
            std = log_mel.std(dim=-1, keepdim=True)
            log_mel = (log_mel - mean) / (std + 1e-8)

        return log_mel
