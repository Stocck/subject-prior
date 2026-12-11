"""Audio Auto-Encoder module based on Chen et al. (2024) [Nature Machine Intelligence].

Consists of:
1. SpeechEncoder: Spectrogram -> 18 constrained acoustic proxy parameters (f0-like, formant-like, loudness, voicing, noise)
   The reconstruction-only objective does not independently validate these as physiological measurements.
2. DifferentiableSpeechSynthesizer: 18 speech parameters -> reconstructed spectrogram
3. SpeechAutoEncoder: End-to-end differentiable audio auto-encoder
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeechEncoder(nn.Module):
    """Maps spectrogram [B, F, T] to 18 constrained acoustic proxy parameters [B, 18, T].

    Without supervised formant/F0/voicing labels, these bottleneck values are not guaranteed
    to be identifiable or physiologically interpretable despite their constrained ranges.

    18 Parameters at each time step t:
    - 1: Pitch f0 (fundamental frequency)
    - 6: Formant frequencies f1..f6
    - 6: Formant amplitudes a1..a6
    - 1: Broadband noise frequency f_unvoice
    - 1: Broadband noise bandwidth b_unvoice
    - 1: Broadband noise amplitude a_unvoice
    - 1: Voicing weight alpha_t in [0, 1]
    - 1: Loudness L_t
    """

    def __init__(
        self,
        in_freq_bins: int = 80,
        f0_min: float = 60.0,
        f0_max: float = 400.0,
        f_max: float = 8000.0,
    ) -> None:
        super().__init__()
        self.in_freq_bins = in_freq_bins
        self.f0_min = f0_min
        self.f0_max = f0_max
        self.f_max = f_max

        # Temporal convolutional feature extractor
        self.conv1 = nn.Conv1d(in_freq_bins, 128, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        # Parameter prediction heads (Channel MLPs)
        self.head_f0 = nn.Conv1d(128, 1, kernel_size=1)
        self.head_formant_freqs = nn.Conv1d(128, 6, kernel_size=1)
        self.head_formant_amps = nn.Conv1d(128, 6, kernel_size=1)
        self.head_unvoice_freq = nn.Conv1d(128, 1, kernel_size=1)
        self.head_unvoice_bw = nn.Conv1d(128, 1, kernel_size=1)
        self.head_unvoice_amp = nn.Conv1d(128, 1, kernel_size=1)
        self.head_alpha = nn.Conv1d(128, 1, kernel_size=1)
        self.head_loudness = nn.Conv1d(128, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: [B, F, T] spectrogram.

        returns dict with 18 parameters tensor [B, 18, T] and individual parameter fields.
        """
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))

        # f0 in [f0_min, f0_max]
        f0 = self.f0_min + (self.f0_max - self.f0_min) * torch.sigmoid(self.head_f0(h))
        # Formant freqs f1..f6 in range [100, 7500] Hz
        formant_freqs = 100.0 + 7400.0 * torch.sigmoid(self.head_formant_freqs(h))
        # Formant amps a1..a6 (non-negative)
        formant_amps = F.softplus(self.head_formant_amps(h))
        # Unvoice params
        f_unvoice = 500.0 + 7000.0 * torch.sigmoid(self.head_unvoice_freq(h))
        b_unvoice = 2000.0 + 4000.0 * torch.sigmoid(self.head_unvoice_bw(h))
        a_unvoice = F.softplus(self.head_unvoice_amp(h))
        # Alpha (voicing weight) in [0, 1]
        alpha = torch.sigmoid(self.head_alpha(h))
        # Loudness (non-negative)
        loudness = F.softplus(self.head_loudness(h))

        # Concatenate into unified [B, 18, T] tensor
        params = torch.cat(
            [
                f0,
                formant_freqs,
                formant_amps,
                f_unvoice,
                b_unvoice,
                a_unvoice,
                alpha,
                loudness,
            ],
            dim=1,
        )

        return {
            "params": params,
            "f0": f0,
            "formant_freqs": formant_freqs,
            "formant_amps": formant_amps,
            "f_unvoice": f_unvoice,
            "b_unvoice": b_unvoice,
            "a_unvoice": a_unvoice,
            "alpha": alpha,
            "loudness": loudness,
        }


class DifferentiableSpeechSynthesizer(nn.Module):
    """Differentiable Speech Synthesizer: 18 acoustic proxy parameters -> log-Mel power [B, F, T].

    Uses soft mixing between harmonic voice pathway and noise pathway.
    """

    def __init__(
        self,
        out_freq_bins: int = 80,
        sample_rate: float = 48000.0,
        f_min: float = 80.0,
        f_max: float = 7600.0,
    ) -> None:
        super().__init__()
        self.out_freq_bins = out_freq_bins
        self.sample_rate = sample_rate
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        if not (0.0 <= self.f_min < self.f_max <= self.sample_rate / 2):
            raise ValueError("Mel frequency limits must lie within [0, Nyquist].")
        # Torchaudio's default HTK mel scale, matching LogMelSpectrogram.
        mel_min = 2595.0 * torch.log10(torch.tensor(1.0 + self.f_min / 700.0))
        mel_max = 2595.0 * torch.log10(torch.tensor(1.0 + self.f_max / 700.0))
        mel_points = torch.linspace(float(mel_min), float(mel_max), out_freq_bins + 2)
        hz_points = 700.0 * (torch.pow(10.0, mel_points / 2595.0) - 1.0)
        # Mel filter-bank centre frequencies (drop the two outer edge points).
        self.register_buffer("mel_frequencies", hz_points[1:-1])

        # Speaker-specific learnable prototype filter parameters & background noise
        # 6 formants + 1 unvoice = 7 prototype filters
        self.prototype_filters = nn.Parameter(torch.ones(7, 80))
        self.background_noise = nn.Parameter(torch.zeros(out_freq_bins))

        # Learnable bandwidth mapping parameters: b_i = a * (f_i - f_theta) + b_0
        self.b_slope = nn.Parameter(torch.tensor(0.05))
        self.b_intercept = nn.Parameter(torch.tensor(100.0))

    def _formant_filter(
        self, freq: torch.Tensor, amp: torch.Tensor, freq_grid: torch.Tensor
    ) -> torch.Tensor:
        """Constructs formant filter magnitude response in frequency domain.

        freq: [B, 1, T] or [B, 6, T]
        amp: [B, 1, T] or [B, 6, T]
        freq_grid: [1, F, 1]
        """
        bw = F.softplus(self.b_slope * (freq - 500.0) + self.b_intercept) + 50.0
        # Lorentzian / Gaussian shape around center frequency
        response = amp * torch.exp(-0.5 * ((freq_grid - freq) / bw) ** 2)
        return response

    def forward(self, param_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        """Synthesizes unnormalised log-Mel power from the parameter dictionary."""
        f0 = param_dict["f0"]  # [B, 1, T]
        formant_freqs = param_dict["formant_freqs"]  # [B, 6, T]
        formant_amps = param_dict["formant_amps"]  # [B, 6, T]
        f_unvoice = param_dict["f_unvoice"]  # [B, 1, T]
        a_unvoice = param_dict["a_unvoice"]  # [B, 1, T]
        alpha = param_dict["alpha"]  # [B, 1, T]
        loudness = param_dict["loudness"]  # [B, 1, T]

        B_size, _, T_size = f0.shape
        device = f0.device

        # Frequency grid [1, F, 1]
        freq_grid = self.mel_frequencies.to(device=device, dtype=f0.dtype).view(1, self.out_freq_bins, 1)

        # 1. Voiced Pathway (Sum of 6 formant filters modulated by harmonic excitation)
        voiced_response = torch.zeros(B_size, self.out_freq_bins, T_size, device=device)
        for i in range(6):
            f_i = formant_freqs[:, i : i + 1, :]
            a_i = formant_amps[:, i : i + 1, :]
            prototype = F.softplus(self.prototype_filters[i]).view(1, self.out_freq_bins, 1)
            voiced_response = voiced_response + self._formant_filter(f_i, a_i, freq_grid) * prototype

        # Harmonic comb: energy is concentrated near integer multiples of f0.
        safe_f0 = torch.clamp(f0, min=20.0)
        harmonic_number = torch.round(freq_grid / safe_f0).clamp(min=1.0)
        harmonic_distance = torch.abs(freq_grid - harmonic_number * safe_f0)
        harmonic = torch.exp(-0.5 * (harmonic_distance / 25.0) ** 2)
        voiced_spec = voiced_response * harmonic

        # 2. Unvoiced Pathway (Broadband filter + white noise excitation)
        bw_unvoice = param_dict["b_unvoice"]
        unvoiced_filter = a_unvoice * torch.exp(
            -0.5 * ((freq_grid - f_unvoice) / torch.clamp(bw_unvoice, min=500.0)) ** 2
        )
        unvoiced_filter = unvoiced_filter * F.softplus(self.prototype_filters[6]).view(1, self.out_freq_bins, 1)
        # Use the expectation of U[0, 1] instead of fresh random noise on every forward pass.
        noise_excitation = torch.full_like(unvoiced_filter, 0.5)
        unvoiced_spec = unvoiced_filter * noise_excitation

        # 3. Soft Mix with Voice Weight alpha_t and Loudness L_t
        mixed_spec = alpha * voiced_spec + (1.0 - alpha) * unvoiced_spec
        linear_mel_power = loudness * mixed_spec + F.softplus(self.background_noise).view(1, -1, 1)
        # AudioPreprocessor returns unnormalised log Mel power; keep the reconstruction in that domain.
        return torch.log(torch.clamp(linear_mel_power, min=1e-8))


class SpeechAutoEncoder(nn.Module):
    """Log-Mel autoencoder with an 18-channel constrained but unsupervised bottleneck."""

    def __init__(self, freq_bins: int = 80, sample_rate: float = 48000.0) -> None:
        super().__init__()
        self.encoder = SpeechEncoder(in_freq_bins=freq_bins)
        self.synthesizer = DifferentiableSpeechSynthesizer(
            out_freq_bins=freq_bins, sample_rate=sample_rate
        )

    def forward(self, spectrogram: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """spectrogram: [B, F, T]

        returns: (reconstructed_spectrogram [B, F, T], speech_params_dict)
        """
        param_dict = self.encoder(spectrogram)
        reconstructed = self.synthesizer(param_dict)
        return reconstructed, param_dict
