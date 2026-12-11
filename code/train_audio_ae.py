from __future__ import annotations

import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from speech_decoding.models.audio_ae import SpeechAutoEncoder
from speech_decoding.preprocessing.audio import AudioPreprocessor
from speech_decoding.utils.seed import set_seed


def train_audio_ae(
    data_path: str = "./data",
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    out_checkpoint: str = "checkpoints/audio_ae_checkpoint_v2.pt",
    comet_key: str | None = None,
    comet_project: str = "seeg-speech-decoding",
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SEED] Random Seed: {seed}")
    print(f"[DEVICE] Using device: {device}")
    print(f"[DATA] Data path: {data_path}")

    experiment = None
    if comet_key:
        try:
            import comet_ml
            experiment = comet_ml.Experiment(
                api_key=comet_key,
                project_name=comet_project,
                auto_output_logging="simple",
            )
            experiment.log_parameters({"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed})
        except ImportError:
            print("[WARN] comet_ml not installed. Skipping Comet logging.")

    model = SpeechAutoEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    data_dir = Path(data_path)
    audio_files = sorted(data_dir.rglob("*.wav")) if data_dir.exists() else []
    if not audio_files:
        raise FileNotFoundError(
            f"No .wav files found under {data_path!r}. Refusing to train Audio-AE on synthetic data."
        )
    print(f"[AUDIO] Found {len(audio_files)} .wav audio files for Auto-Encoder training.")
    preprocessor = AudioPreprocessor(sample_rate=48000, target_frame_rate=100.0, n_mels=80)
    specs = []
    for p in audio_files[:200]:
        try:
            import torchaudio
            waveform, sr = torchaudio.load(p)
            if sr != 48000:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=48000)
                waveform = resampler(waveform)
            mono = waveform.mean(dim=0)
            spec = preprocessor(mono)
            if spec.shape[-1] >= 100:
                # Non-overlapping one-second training chunks; do not discard the rest of a recording.
                for frame_start in range(0, spec.shape[-1] - 99, 100):
                    chunk = spec[..., frame_start:frame_start + 100]
                    if chunk.shape[-1] == 100:
                        specs.append(chunk)
        except Exception as exc:
            print(f"[WARN] Skipping unreadable audio file {p}: {exc}")
    if not specs:
        raise RuntimeError(
            "No usable .wav recordings (need at least 1 second after resampling). "
            "No synthetic fallback is permitted."
        )
    specs_tensor = torch.stack(specs)
    dataset = TensorDataset(specs_tensor)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print(f"[TRAIN] Starting Audio Auto-Encoder training ({epochs} epochs)...")
    print("[NOTE] The 18-channel bottleneck is reconstruction-trained; physical interpretability requires separate supervision/validation.")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False)
        for (spec_b,) in pbar:
            spec_b = spec_b.to(device)
            optimizer.zero_grad()
            reconstructed, param_dict = model(spec_b)
            loss = F.mse_loss(reconstructed, spec_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Avg MSS Loss: {avg_loss:.4f}")
        if experiment:
            experiment.log_metric("mss_loss", avg_loss, step=epoch)

    out_path = Path(out_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 2,
            "model_state_dict": model.state_dict(),
            "metadata": {
                "audio_representation": "unnormalized_log_mel_power",
                "sample_rate": 48000,
                "n_mels": 80,
                "window_frames": 100,
                "synthetic_data": False,
            },
        },
        out_path,
    )
    print(f"[OK] Training complete! Checkpoint saved to {out_path}")
    if experiment:
        experiment.end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Audio Auto-Encoder on speech spectrograms")
    parser.add_argument("--data_path", "--data_dir", "--audio_dir", type=str, default="./data", help="Path to audio directory")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out_checkpoint", "--save_path", type=str, default="checkpoints/audio_ae_checkpoint_v2.pt", help="Checkpoint save path")
    parser.add_argument("--comet_key", type=str, default=None)
    parser.add_argument("--comet_project", type=str, default="seeg-speech-decoding")

    args = parser.parse_args()

    train_audio_ae(
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_checkpoint=args.out_checkpoint,
        comet_key=args.comet_key,
        comet_project=args.comet_project,
    )
