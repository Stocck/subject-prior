"""Preprocessing pipeline integration & time alignment for sEEG and Speech.

Provides the Preprocessor class to convert raw window dictionaries into
aligned PyTorch tensors ready for model training.
"""
from __future__ import annotations

from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from scipy.signal import resample_poly
from fractions import Fraction

from .ieeg import IEEGPreprocessor
from .audio import AudioPreprocessor


def align_time_dimensions(
    eeg_tensor: torch.Tensor,
    audio_spec: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trim or pad time dimensions so that eeg_tensor [C, T_eeg] and audio_spec [n_mels, T_audio] match.

    Parameters
    ----------
    eeg_tensor : torch.Tensor
        High-Gamma sEEG tensor [C, T_eeg].
    audio_spec : torch.Tensor
        Log-Mel Spectrogram tensor [n_mels, T_audio].

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Aligned tensors of shapes [C, T_min] and [n_mels, T_min].
    """
    t_eeg = eeg_tensor.shape[-1]
    t_audio = audio_spec.shape[-1]
    # With a shared 100 Hz clock, centred STFT can differ by one frame.
    # Larger discrepancies indicate a sampling-rate/clock problem; do not hide it by trimming.
    if abs(t_eeg - t_audio) > 1:
        raise ValueError(
            f"EEG/audio frame counts differ by more than one frame ({t_eeg} vs {t_audio}); "
            "check stream clocks and resampling."
        )
    min_t = min(t_eeg, t_audio)

    eeg_aligned = eeg_tensor[..., :min_t]
    audio_aligned = audio_spec[..., :min_t]
    return eeg_aligned, audio_aligned


class WindowTransformPipeline:
    """Integrated transform pipeline for raw data windows.

    Converts dictionary outputs from WindowDataset into preprocessed,
    time-aligned PyTorch tensors.

    Parameters
    ----------
    eeg_target_fs : float
        Target sampling rate for sEEG High-Gamma envelopes (Hz).
    audio_sample_rate : int
        Original audio sampling rate (Hz).
    n_mels : int
        Number of Mel spectrogram channels.
    """

    def __init__(
        self,
        eeg_target_fs: float = 100.0,
        audio_sample_rate: int = 48000,
        n_mels: int = 80,
    ) -> None:
        self.ieeg_preprocessor = IEEGPreprocessor(target_fs=eeg_target_fs)
        self.audio_preprocessor = AudioPreprocessor(
            sample_rate=audio_sample_rate,
            target_frame_rate=eeg_target_fs,
            n_mels=n_mels,
        )

    def process_sample(
        self,
        raw_sample: Dict[str, Any],
        eeg_fs: float,
        audio_fs: Optional[float] = 48000.0,
    ) -> Dict[str, Any]:
        """Preprocess a single raw window sample dict.

        Parameters
        ----------
        raw_sample : dict
            Dictionary containing 'eeg' and/or 'audio' raw arrays/tensors.
        eeg_fs : float
            Sampling rate of the raw iEEG stream.
        audio_fs : float, optional
            Sampling rate of the raw Audio stream.

        Returns
        -------
        dict
            Preprocessed sample with aligned 'eeg_hg' and 'log_mel' tensors.
        """
        output = {k: v for k, v in raw_sample.items() if k not in ('eeg', 'audio')}

        eeg_hg = None
        log_mel = None

        if 'eeg' in raw_sample:
            eeg_raw = raw_sample['eeg'].numpy() if isinstance(raw_sample['eeg'], torch.Tensor) else raw_sample['eeg']
            eeg_hg = self.ieeg_preprocessor(eeg_raw, orig_fs=eeg_fs)

        if 'audio' in raw_sample and audio_fs is not None:
            audio_raw = raw_sample['audio'].detach().cpu().numpy() if isinstance(raw_sample['audio'], torch.Tensor) else raw_sample['audio']
            source_fs = float(audio_fs)
            target_fs = float(self.audio_preprocessor.sample_rate)
            if not (source_fs > 0):
                raise ValueError(f"Invalid audio sampling rate: {audio_fs!r}")
            if abs(source_fs - target_fs) > 1e-6:
                # Rational polyphase resampling keeps the waveform clock tied to the EEG window.
                ratio = Fraction(target_fs / source_fs).limit_denominator(10000)
                audio_raw = resample_poly(audio_raw, ratio.numerator, ratio.denominator, axis=-1)
            log_mel = self.audio_preprocessor(audio_raw)

        if eeg_hg is not None and log_mel is not None:
            eeg_hg, log_mel = align_time_dimensions(eeg_hg, log_mel)

        if eeg_hg is not None:
            output['eeg_hg'] = eeg_hg
        if log_mel is not None:
            output['log_mel'] = log_mel

        return output
