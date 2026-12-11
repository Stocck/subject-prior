from __future__ import annotations

import torch
import speech_decoding as sd
from speech_decoding.models import InterpretableSEEGDecoder, EnvelopeDetector


def test_interpretable_decoder():
    print("=== Testing Stage 3: Interpretable sEEG Speech Decoder ===")

    # 1. Create Model
    batch_size = 4
    n_channels = 64     # 64 sEEG channels
    n_branches = 16     # 16 ED branches
    n_h = 31            # bandpass length
    k = 31              # lowpass length
    n_e = 100           # envelope frames (e.g. 1 second at 100 Hz)
    rf = n_h + k + n_e - 2  # input window length = 31 + 31 + 100 - 2 = 160

    print(f"Creating InterpretableSEEGDecoder with {n_channels} channels and {n_branches} branches...")
    model = InterpretableSEEGDecoder(
        n_channels=n_channels,
        n_branches=n_branches,
        n_h=n_h,
        k=k,
        n_e=n_e,
        temporal_hidden=128,
        num_speech_params=18,
        num_classes=140,
        use_lstm=False,
    )

    # 2. Test Forward Pass
    x_seeg = torch.randn(batch_size, n_channels, rf)
    outputs = model(x_seeg)

    print("\n--- Forward Pass Output Shapes ---")
    print(f"Input sEEG shape           : {x_seeg.shape}")
    print(f"ED Envelopes shape         : {outputs['envelopes'].shape}")
    print(f"Temporal Features shape    : {outputs['temporal_features'].shape}")
    print(f"NN_1 Speech Params shape   : {outputs['speech_params'].shape}")
    print(f"NN_2 Class Logits shape    : {outputs['class_logits'].shape}")

    assert outputs["envelopes"].shape == (batch_size, n_branches, n_e)
    assert outputs["speech_params"].shape == (batch_size, 18, n_e)
    assert outputs["class_logits"].shape == (batch_size, 140)
    print("Forward Pass PASS!")

    # 3. Test Interpretability Methods (g_m and Q_m)
    print("\n--- Testing Physiological Interpretability Calculation ---")
    R_y = torch.eye(n_channels)  # Mock covariance matrix [64, 64]
    P_vv = torch.ones(n_branches, 257)  # Mock PSD [16, 257]

    interp = model.interpret(R_y=R_y, P_vv=P_vv)
    print(f"Spatial Patterns g_m shape : {interp['spatial_patterns'].shape}")
    print(f"Spectral Patterns Q_m shape: {interp['spectral_patterns'].shape}")

    assert interp["spatial_patterns"].shape == (n_branches, n_channels)
    assert interp["spectral_patterns"].shape == (n_branches, 257)
    print("Interpretability Calculation PASS!")

    print("\n=== All Stage 3 Decoder Tests Passed Successfully! ===")


if __name__ == "__main__":
    test_interpretable_decoder()
