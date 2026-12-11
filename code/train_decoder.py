from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure local library is importable
sys.path.insert(0, str(Path(__file__).parent))

from speech_decoding.io.subject_recording import SubjectRecording
from speech_decoding.io.sampler import UniformStartEmpiricalLengthSampler
from speech_decoding.io.dataset import WindowDataset, materialize
from speech_decoding.preprocessing.transform import WindowTransformPipeline
from speech_decoding.models import InterpretableSEEGDecoder, SpeechAutoEncoder
from speech_decoding.utils.scheduler import ThreePhaseLRScheduler
from speech_decoding.utils.seed import set_seed


def pearson_r(x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean Pearson correlation over batch and parameter channels, computed over time."""
    x = x.detach().float()
    y = y.detach().float()
    x = x - x.mean(dim=-1, keepdim=True)
    y = y - y.mean(dim=-1, keepdim=True)
    numerator = (x * y).sum(dim=-1)
    denominator = torch.sqrt((x.square().sum(dim=-1) * y.square().sum(dim=-1)).clamp_min(1e-12))
    corr = numerator / denominator
    valid = torch.isfinite(corr)
    return float(corr[valid].mean().item()) if valid.any() else 0.0


def normalized_parameter_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Balance the 18 constrained acoustic proxy parameters by temporal scale."""
    scale = target.detach().std(dim=(0, 2), keepdim=True, unbiased=False).clamp_min(1.0)
    return torch.mean(((pred - target) / scale) ** 2)


def build_chronological_splits(
    windows: list[tuple[float, float]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    gap_s: float | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Chronological splits with a purge gap so windows cannot overlap across splits."""
    if not windows:
        return [], [], []
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")
    ordered = sorted((float(a), float(b)) for a, b in windows)
    if any(not np.isfinite([a, b]).all() or a >= b for a, b in ordered):
        raise ValueError("Each window must contain finite start < end")
    duration = max(b - a for a, b in ordered)
    purge = duration if gap_s is None else max(float(gap_s), duration)
    t0 = ordered[0][0]
    t1 = max(b for _, b in ordered)
    train_cut = t0 + (t1 - t0) * train_ratio
    val_cut = t0 + (t1 - t0) * (train_ratio + val_ratio)
    train = [(a, b) for a, b in ordered if b <= train_cut]
    val = [(a, b) for a, b in ordered if a >= train_cut + purge and b <= val_cut]
    test = [(a, b) for a, b in ordered if a >= val_cut + purge]
    return train, val, test


def _load_audio_ae_checkpoint(path: str, model: SpeechAutoEncoder, device: torch.device) -> None:
    if not path:
        raise ValueError("ae_checkpoint is required; direct Log-Mel-to-18-parameter slicing is invalid.")
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Audio-AE checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 2:
        raise RuntimeError(
            "Incompatible Audio-AE checkpoint. Retrain it with the corrected train_audio_ae.py; "
            "legacy or unversioned checkpoints may have been trained on synthetic/mismatched targets."
        )
    metadata = payload.get("metadata", {})
    expected = {
        "audio_representation": "unnormalized_log_mel_power",
        "sample_rate": 48000,
        "n_mels": 80,
        "synthetic_data": False,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"Audio-AE checkpoint metadata mismatch for {key!r}: expected {value!r}.")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def train_decoder(config: dict) -> None:
    experiment_name = config.get("experiment_name", "seeg_speech_decoding")
    data_path = config.get("data_path", "/workspace/data")
    subject_id = config.get("subject_id", "sub-01")
    epochs = int(config.get("epochs", 20))
    batch_size = int(config.get("batch_size", 16))
    lr = float(config.get("lr", 1e-3))
    n_branches = int(config.get("n_branches", 16))
    seed = int(config.get("seed", 42))
    warmup_ratio = float(config.get("warmup_ratio", 0.1))
    stable_ratio = float(config.get("stable_ratio", 0.5))
    decay_ratio = float(config.get("decay_ratio", 0.4))
    gamma = float(config.get("gamma", 0.5))
    ae_checkpoint = config.get("ae_checkpoint")
    comet_key = config.get("comet_key")
    comet_project = config.get("comet_project", "seeg-speech-decoding")
    output_dir = config.get("output_dir", "/workspace/scratch/checkpoints")
    allow_synthetic_demo = bool(config.get("allow_synthetic_demo", False))

    if epochs <= 0 or batch_size <= 0 or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive")
    ratios = np.asarray([warmup_ratio, stable_ratio, decay_ratio], dtype=float)
    if not np.all(np.isfinite(ratios)) or np.any(ratios < 0) or ratios.sum() <= 0:
        raise ValueError("Scheduler ratios must be finite, non-negative and have a positive sum")
    ratios /= ratios.sum()

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EXP] {experiment_name} | seed={seed} | device={device}")
    os.makedirs(output_dir, exist_ok=True)

    experiment = None
    if comet_key:
        try:
            import comet_ml
            experiment = comet_ml.Experiment(api_key=comet_key, project_name=comet_project, auto_output_logging="simple")
            experiment.set_name(experiment_name)
            experiment.log_parameters(config)
        except ImportError:
            print("[WARN] comet_ml not installed. Skipping Comet logging.")

    # A new, validated Audio-AE checkpoint is mandatory: slicing 18 Mel bins is not a valid target.
    audio_ae = SpeechAutoEncoder().to(device)
    _load_audio_ae_checkpoint(ae_checkpoint, audio_ae, device)
    print(f"[LOCKED] Loaded validated Audio-AE v2 checkpoint: {ae_checkpoint}")

    sub_folder = Path(data_path)
    if (sub_folder / subject_id).is_dir():
        sub_folder = sub_folder / subject_id

    rec = None
    try:
        try:
            rec = SubjectRecording.from_folder(sub_folder, load_audio=True)
            if rec._audio is None:
                raise RuntimeError("Matching audio stream is unavailable; refusing to replace speech with silence.")
            n_channels = len(rec.channel_names)
            ranges = rec.time_ranges_s
            if "eeg" not in ranges or "audio" not in ranges:
                raise RuntimeError("Both EEG and audio streams are required.")
            # ED block uses valid 33-tap band-pass + 33-tap low-pass filters.
            # Its first output frame corresponds to the right edge of 64 past EEG samples.
            eeg_context_s = (33 + 33 - 2) / 100.0
            min_target = max(r[0] for r in ranges.values()) + eeg_context_s + 1e-3
            max_target = min(r[1] for r in ranges.values()) - 1e-3
            win_len, step = 1.0, 0.5
            all_windows = [(float(t), float(t + win_len)) for t in np.arange(min_target, max_target - win_len, step)]
        except Exception as err:
            if rec is not None:
                rec.close()
                rec = None
            if not allow_synthetic_demo:
                raise RuntimeError(
                    "Could not load a synchronized real EEG+audio recording. Synthetic mode is disabled."
                ) from err
            print(f"[WARN] Explicit synthetic smoke-test mode: {err}. No scientific checkpoint will be saved.")
            n_channels = 64
            eeg_context_s = (33 + 33 - 2) / 100.0
            all_windows = [(float(t), float(t + 1.0)) for t in np.arange(eeg_context_s, 299.0, 0.5)]
            rec = None

        if len(all_windows) < 10:
            raise RuntimeError(f"Too few usable one-second windows ({len(all_windows)}).")

        train_wins, val_wins, test_wins = build_chronological_splits(all_windows, 0.7, 0.2)
        print(f"[SPLITS] Purged chronological split: train={len(train_wins)}, val={len(val_wins)}, test={len(test_wins)}")
        if not train_wins or not val_wins or not test_wins:
            raise RuntimeError("Purged train/validation/test split is empty; provide a longer recording.")

        pipeline = WindowTransformPipeline(eeg_target_fs=100.0, audio_sample_rate=48000, n_mels=80)
        decoder = InterpretableSEEGDecoder(
            n_channels=n_channels, n_branches=n_branches, n_h=33, k=33, n_e=100,
            temporal_hidden=128, num_speech_params=18, num_classes=140, use_lstm=False,
        ).to(device)
        optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=1e-4)

        warmup_steps = int(round(epochs * ratios[0]))
        stable_steps = int(round(epochs * ratios[1]))
        decay_steps = max(0, epochs - warmup_steps - stable_steps)
        if warmup_steps + stable_steps + decay_steps == 0:
            raise ValueError("Invalid scheduler phase lengths")
        scheduler = ThreePhaseLRScheduler(
            optimizer=optimizer, total_steps=epochs, warmup_steps=warmup_steps,
            stable_steps=stable_steps, decay_steps=max(1, decay_steps), gamma=gamma,
            warmup_start_factor=0.01,
        )

        def get_batch(wins: list[tuple[float, float]], bsize: int):
            for i in range(0, len(wins), bsize):
                batch_windows = wins[i:i + bsize]
                if rec is None:
                    # 64-sample causal context + 100 target frames = 164 EEG frames.
                    eeg_batch = torch.randn(len(batch_windows), n_channels, 164)
                    mel_batch = torch.randn(len(batch_windows), 80, 100)
                else:
                    eeg_samples, audio_samples = [], []
                    for target_start, target_end in batch_windows:
                        eeg_slice = rec.get_eeg(target_start - eeg_context_s, target_end).data
                        audio_slice = rec.get_audio(target_start, target_end).data
                        eeg_out = pipeline.process_sample(
                            {"eeg": eeg_slice}, eeg_fs=rec._eeg.rate,
                        )
                        audio_out = pipeline.process_sample(
                            {"audio": audio_slice}, eeg_fs=rec._eeg.rate, audio_fs=rec._audio.rate,
                        )
                        eeg_samples.append(eeg_out["eeg_hg"])
                        # centred STFT emits 101 frames for a 1.00 s clip; keep frames 0..99.
                        audio_samples.append(audio_out["log_mel"][..., :100])
                    eeg_batch = torch.stack(eeg_samples)
                    mel_batch = torch.stack(audio_samples)
                if eeg_batch.shape[-1] != 164 or mel_batch.shape[-1] != 100:
                    raise RuntimeError(
                        f"Expected aligned causal input/target lengths EEG=164, audio=100; "
                        f"got EEG={eeg_batch.shape[-1]}, audio={mel_batch.shape[-1]}"
                    )
                yield eeg_batch.to(device), mel_batch.to(device)

        def targets_for(mel_batch: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return audio_ae.encoder(mel_batch)["params"]

        best_val_loss = float("inf")
        checkpoint_path = Path(output_dir) / f"decoder_{experiment_name}_best.pt"
        for epoch in range(epochs):
            phase = scheduler.get_phase(epoch)
            decoder.train()
            train_losses, train_pccs = [], []
            for eeg_batch, mel_batch in tqdm(get_batch(train_wins, batch_size), desc=f"Epoch {epoch+1:02d}/{epochs:02d} [{phase}]", leave=False):
                optimizer.zero_grad(set_to_none=True)
                speech_pred = decoder(eeg_batch)["speech_params"]
                target = targets_for(mel_batch)
                if speech_pred.shape != target.shape:
                    raise RuntimeError(f"Decoder/target shape mismatch: {speech_pred.shape} vs {target.shape}")
                loss = normalized_parameter_mse(speech_pred, target)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss; aborting rather than saving a corrupt checkpoint.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.item()))
                train_pccs.append(pearson_r(speech_pred, target))

            scheduler.step()
            decoder.eval()
            val_losses, val_pccs = [], []
            with torch.no_grad():
                for eeg_batch, mel_batch in get_batch(val_wins, batch_size):
                    speech_pred = decoder(eeg_batch)["speech_params"]
                    target = targets_for(mel_batch)
                    val_losses.append(float(normalized_parameter_mse(speech_pred, target).item()))
                    val_pccs.append(pearson_r(speech_pred, target))

            avg_train_loss = float(np.mean(train_losses))
            avg_train_pcc = float(np.mean(train_pccs))
            avg_val_loss = float(np.mean(val_losses))
            avg_val_pcc = float(np.mean(val_pccs))
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch+1:02d}/{epochs:02d} [{phase.upper()}] | LR={current_lr:.2e} | "
                f"train loss={avg_train_loss:.5f}, PCC={avg_train_pcc:.3f} | "
                f"val loss={avg_val_loss:.5f}, PCC={avg_val_pcc:.3f}"
            )
            if experiment:
                experiment.log_metrics({"train_loss": avg_train_loss, "train_pcc": avg_train_pcc,
                                        "val_loss": avg_val_loss, "val_pcc": avg_val_pcc,
                                        "learning_rate": current_lr}, step=epoch + 1)
            if avg_val_loss < best_val_loss and rec is not None:
                best_val_loss = avg_val_loss
                torch.save(decoder.state_dict(), checkpoint_path)

        if rec is None:
            print("[SMOKE TEST] Forward/training path completed. No scientific checkpoint was written.")
        else:
            if not checkpoint_path.is_file():
                raise RuntimeError("No best validation checkpoint was saved.")
            decoder.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True), strict=True)
            decoder.eval()
            test_losses, test_pccs = [], []
            with torch.no_grad():
                for eeg_batch, mel_batch in get_batch(test_wins, batch_size):
                    speech_pred = decoder(eeg_batch)["speech_params"]
                    target = targets_for(mel_batch)
                    test_losses.append(float(normalized_parameter_mse(speech_pred, target).item()))
                    test_pccs.append(pearson_r(speech_pred, target))
            test_loss = float(np.mean(test_losses))
            test_pcc = float(np.mean(test_pccs))
            print(f"[TEST] Held-out test loss={test_loss:.5f}, PCC={test_pcc:.3f}")
            if experiment:
                experiment.log_metrics({"test_loss": test_loss, "test_pcc": test_pcc})
            print(f"[OK] Best decoder checkpoint: {checkpoint_path}")

    finally:
        if rec is not None:
            rec.close()
        if experiment:
            experiment.end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Interpretable sEEG Speech Decoder")
    parser.add_argument("--config", type=str, default="config.json", help="Path to JSON configuration file")
    parser.add_argument("--experiment_name", type=str, default=None, help="Experiment name")
    parser.add_argument("--data_path", type=str, default=None, help="Path to BIDS dataset")
    parser.add_argument("--subject_id", type=str, default=None, help="Subject ID")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--n_branches", type=int, default=None, help="Number of ED-block branches")
    parser.add_argument("--ae_checkpoint", type=str, default=None, help="Path to frozen Audio AE checkpoint")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    
    args = parser.parse_args()

    # Load JSON config
    config = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        print(f"[CONFIG] Loaded configuration from JSON file: {args.config}")

    # Override CLI parameters
    cli_args = vars(args)
    for k, v in cli_args.items():
        if k != "config" and v is not None:
            config[k] = v
            print(f"[OVERRIDE] CLI Override -> {k}: {v}")

    train_decoder(config)
