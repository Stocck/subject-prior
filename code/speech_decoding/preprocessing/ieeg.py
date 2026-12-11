"""sEEG / iEEG Preprocessing module for High-Gamma envelope extraction.

Functions and classes for notch filtering, high-gamma bandpass filtering (70-150 Hz),
Hilbert envelope extraction, resampling, and channel-wise z-score normalization.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import scipy.signal as signal
import torch


def notch_filter(
    data: np.ndarray,
    fs: float,
    freqs: Union[float, Sequence[float]] = (50.0, 100.0, 150.0),
    q: float = 30.0,
) -> np.ndarray:
    """Apply IIR notch filter(s) to remove powerline noise and harmonics.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (C, T) or (T,).
    fs : float
        Sampling frequency in Hz.
    freqs : float or tuple of float
        Notch frequencies in Hz.
    q : float
        Quality factor.

    Returns
    -------
    np.ndarray
        Notch-filtered signal of same shape.
    """
    if isinstance(freqs, (int, float)):
        freqs = [float(freqs)]

    filtered = np.copy(data)
    for f0 in freqs:
        if f0 < fs / 2:
            b, a = signal.iirnotch(w0=f0, Q=q, fs=fs)
            filtered = signal.filtfilt(b, a, filtered, axis=-1)
    return filtered


def extract_high_gamma_envelope(
    data: np.ndarray,
    fs: float,
    band: Tuple[float, float] = (70.0, 150.0),
    order: int = 4,
) -> np.ndarray:
    """Extract High-Gamma analytic envelope via Butterworth bandpass and Hilbert transform.

    Parameters
    ----------
    data : np.ndarray
        iEEG signal array of shape (C, T).
    fs : float
        Original sampling rate in Hz.
    band : (float, float)
        Passband frequencies in Hz (default: 70-150 Hz).
    order : int
        Filter order for Butterworth bandpass.

    Returns
    -------
    np.ndarray
        High-Gamma envelope array of shape (C, T).
    """
    nyq = 0.5 * fs
    low = band[0] / nyq
    high = band[1] / nyq

    if high >= 1.0:
        high = 0.99  # Clamp below Nyquist limit

    b, a = signal.butter(order, [low, high], btype='bandpass')
    bandpassed = signal.filtfilt(b, a, data, axis=-1)

    # Hilbert transform to compute analytic signal amplitude
    analytic = signal.hilbert(bandpassed, axis=-1)
    envelope = np.abs(analytic)
    return envelope


def resample_signal(
    data: np.ndarray,
    orig_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Resample signal along the time dimension (axis=-1).

    Parameters
    ----------
    data : np.ndarray
        Array of shape (C, T).
    orig_fs : float
        Original sampling frequency in Hz.
    target_fs : float
        Target sampling frequency in Hz.

    Returns
    -------
    np.ndarray
        Resampled signal array of shape (C, T_new).
    """
    if np.isclose(orig_fs, target_fs):
        return data

    num_samples = int(round(data.shape[-1] * target_fs / orig_fs))
    resampled = signal.resample(data, num_samples, axis=-1)
    return resampled


def zscore_normalize(
    data: Union[np.ndarray, torch.Tensor],
    dim: int = -1,
    eps: float = 1e-8,
) -> Union[np.ndarray, torch.Tensor]:
    """Channel-wise or feature-wise Z-score normalization.

    Parameters
    ----------
    data : np.ndarray or torch.Tensor
        Array / Tensor.
    dim : int
        Axis along which to compute mean and std (default: time axis -1).
    eps : float
        Small constant for numerical stability.

    Returns
    -------
    Normalized array or tensor.
    """
    if isinstance(data, torch.Tensor):
        mean = data.mean(dim=dim, keepdim=True)
        std = data.std(dim=dim, keepdim=True)
        return (data - mean) / (std + eps)
    else:
        mean = np.mean(data, axis=dim, keepdims=True)
        std = np.std(data, axis=dim, keepdims=True)
        return (data - mean) / (std + eps)


class IEEGPreprocessor:
    """Full preprocessing pipeline for sEEG/iEEG signals:
    Notch → High-Gamma Bandpass → Hilbert Envelope → Resample → Z-score.
    """

    def __init__(
        self,
        target_fs: float = 100.0,
        notch_freqs: Tuple[float, ...] = (50.0, 100.0, 150.0),
        high_gamma_band: Tuple[float, float] = (70.0, 150.0),
        normalize: bool = True,
    ) -> None:
        self.target_fs = target_fs
        self.notch_freqs = notch_freqs
        self.high_gamma_band = high_gamma_band
        self.normalize = normalize

    def __call__(self, eeg_raw: np.ndarray, orig_fs: float) -> torch.Tensor:
        """Process raw iEEG signal array [C, T] into PyTorch FloatTensor [C, T_resampled]."""
        # 1. Notch filtering
        eeg_notched = notch_filter(eeg_raw, orig_fs, freqs=self.notch_freqs)

        # 2. High-Gamma Envelope
        eeg_envelope = extract_high_gamma_envelope(eeg_notched, orig_fs, band=self.high_gamma_band)

        # 3. Resample to target sampling rate (e.g. 100 Hz)
        eeg_resampled = resample_signal(eeg_envelope, orig_fs, self.target_fs)

        # 4. Z-score normalization
        if self.normalize:
            eeg_resampled = zscore_normalize(eeg_resampled, dim=-1)

        return torch.from_numpy(eeg_resampled).float()
