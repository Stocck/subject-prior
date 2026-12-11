from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_decoding.models.audio_ae import SpeechAutoEncoder
from speech_decoding.models.full_decoder import InterpretableSEEGDecoder
from speech_decoding.preprocessing.transform import WindowTransformPipeline
from train_decoder import build_chronological_splits


def test_audio_autoencoder_returns_finite_log_mel_with_matching_shape_and_is_deterministic():
    model = SpeechAutoEncoder().eval()
    source = torch.randn(2, 80, 100)
    with torch.no_grad():
        first, params = model(source)
        second, _ = model(source)
    assert first.shape == source.shape
    assert params["params"].shape == (2, 18, 100)
    assert torch.isfinite(first).all()
    assert torch.allclose(first, second)


def test_decoder_accepts_receptive_field_and_emits_18_parameter_frames():
    model = InterpretableSEEGDecoder(
        n_channels=8, n_branches=4, n_h=5, k=5, n_e=20,
        temporal_hidden=16, num_speech_params=18, num_classes=5, use_lstm=False,
    ).eval()
    # rf = n_h + k + n_e - 2 = 28
    with torch.no_grad():
        params = model(torch.randn(2, 8, 28))["speech_params"]
    assert params.shape == (2, 18, 20)
    assert torch.all((params[:, 0] >= 60) & (params[:, 0] <= 400))
    assert torch.all((params[:, 16] >= 0) & (params[:, 16] <= 1))


def test_temporal_decoder_prefix_does_not_depend_on_future_eeg():
    model = InterpretableSEEGDecoder(
        n_channels=8, n_branches=4, n_h=5, k=5, n_e=20,
        temporal_hidden=16, num_speech_params=18, num_classes=5, use_lstm=False,
    ).eval()
    x = torch.randn(1, 8, 28)
    changed = x.clone()
    changed[..., 20:] += 100.0
    with torch.no_grad():
        y = model(x)["speech_params"]
        y_changed = model(changed)["speech_params"]
    # The first output frame only sees EEG samples through input index k+n_h-2 (=8).
    assert torch.allclose(y[..., :1], y_changed[..., :1], atol=1e-6, rtol=1e-6)


def test_chronological_splits_purge_overlapping_windows():
    windows = [(float(t), float(t + 1.0)) for t in np.arange(0.0, 100.0, 0.5)]
    train, val, test = build_chronological_splits(windows)
    assert train and val and test
    assert max(end for _, end in train) <= min(start for start, _ in val)
    assert max(end for _, end in val) <= min(start for start, _ in test)


def test_audio_resampling_path_handles_44100_hz():
    pipeline = WindowTransformPipeline(eeg_target_fs=100.0, audio_sample_rate=48000, n_mels=80)
    audio = np.random.default_rng(7).normal(size=44100).astype(np.float32)
    processed = pipeline.process_sample({"audio": audio}, eeg_fs=2048.0, audio_fs=44100.0)
    assert processed["log_mel"].shape == (80, 101)
    assert torch.isfinite(processed["log_mel"]).all()


def test_nwb_audio_clock_is_rebased_to_matching_nwb_ieeg_origin():
    from speech_decoding.io.subject_recording import _Stream

    paired_nwb_eeg_origin = 9_062_565.622922681
    audio_first_sample_lag = 0.012
    rate = 48_000.0
    timestamps = paired_nwb_eeg_origin + audio_first_sample_lag + np.arange(96_000) / rate
    audio = _Stream(
        np.zeros(96_000, dtype=np.float32),
        rate=rate,
        timestamps=timestamps,
        clock_offset_s=paired_nwb_eeg_origin,
    )

    # The absolute NWB timestamp is converted to the BrainVision-relative
    # recording clock using the matched NWB-iEEG origin, preserving the
    # genuine 12-ms Audio-vs-iEEG start difference.
    assert np.isclose(audio.lower, audio_first_sample_lag, atol=1e-8)
    assert np.isclose(audio.end, audio_first_sample_lag + 2.0, atol=1e-8)
    sliced = audio.read(audio_first_sample_lag, audio_first_sample_lag + 0.1, origin=0.0)
    assert sliced.data.shape[0] == 4_800


def test_rebased_audio_stream_handles_non_monotonic_timestamp_samples():
    from speech_decoding.io.subject_recording import _Stream

    origin = 9_062_565.622922681
    rate = 48_000.0
    timestamps = origin + np.arange(4_800) / rate
    timestamps[1_000] = timestamps[999] - 1e-6
    audio = _Stream(
        np.arange(4_800, dtype=np.float32),
        rate=rate,
        timestamps=timestamps,
        clock_offset_s=origin,
    )
    assert audio.backsteps == 1
    sliced = audio.read(0.0, 0.1, origin=0.0)
    assert sliced.data.size > 0
    assert np.isfinite(sliced.timestamps_s).all()
