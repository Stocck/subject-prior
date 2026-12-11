"""Convert Keras/TensorFlow HDF5 (.h5) Audio Auto-Encoder weights into PyTorch (.pt) format.

This script parses layer weights stored in .h5 format (from Mendeley Data / GitHub release
of Chen et al. 2024 / Flinker Lab) and converts them into a PyTorch state_dict compatible
with SpeechAutoEncoder.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import h5py
import torch
import numpy as np

from speech_decoding.models.audio_ae import SpeechAutoEncoder


def inspect_h5_structure(h5_file: h5py.File) -> dict[str, np.ndarray]:
    """Recursively extract numeric numpy datasets from an HDF5 (.h5) file."""
    weights_dict = {}

    def _visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            arr = np.array(obj)
            # Filter out text/metadata/string byte datasets (e.g., layer_names, attributes)
            if np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
                weights_dict[name] = arr

    h5_file.visititems(_visitor)
    return weights_dict


def convert_h5_to_pt(
    h5_path: str | Path,
    out_pt_path: str | Path = "audio_ae_checkpoint.pt",
    verbose: bool = True,
) -> torch.Tensor:
    """Convert HDF5 weights into PyTorch checkpoint."""
    h5_path = Path(h5_path)
    out_pt_path = Path(out_pt_path)

    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 weight file not found at: {h5_path}")

    if verbose:
        print(f"[READ] Opening HDF5 file: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        h5_weights = inspect_h5_structure(f)

    if verbose:
        print(f"[SEARCH] Discovered {len(h5_weights)} numeric weight datasets in HDF5 file.")

    if not h5_weights:
        raise ValueError(
            f"No numeric weight datasets found in {h5_path}. "
            "Please check if this .h5 file contains model weights or data slices."
        )

    # Instantiate PyTorch model to get expected layer names and shapes
    model = SpeechAutoEncoder()
    state_dict = model.state_dict()

    if verbose:
        print("[SETUP] Mapping Keras/HDF5 arrays to PyTorch state_dict...")

    converted_count = 0
    mapped_state_dict = {}

    for pt_key, pt_tensor in state_dict.items():
        found = False
        pt_shape = tuple(pt_tensor.shape)

        for h5_key, h5_arr in h5_weights.items():
            # Double check numeric array
            if not (np.issubdtype(h5_arr.dtype, np.number) or np.issubdtype(h5_arr.dtype, np.bool_)):
                continue

            h5_tensor = torch.from_numpy(h5_arr).float()

            # Direct shape match
            if tuple(h5_tensor.shape) == pt_shape:
                mapped_state_dict[pt_key] = h5_tensor
                found = True
                converted_count += 1
                break

            # Conv1D transpose: Keras [kernel, in, out] -> PyTorch [out, in, kernel]
            if h5_tensor.ndim == 3 and len(pt_shape) == 3:
                permuted = h5_tensor.permute(2, 1, 0)
                if tuple(permuted.shape) == pt_shape:
                    mapped_state_dict[pt_key] = permuted
                    found = True
                    converted_count += 1
                    break

            # Linear/Dense transpose: Keras [in, out] -> PyTorch [out, in]
            if h5_tensor.ndim == 2 and len(pt_shape) == 2:
                if tuple(h5_tensor.t().shape) == pt_shape:
                    mapped_state_dict[pt_key] = h5_tensor.t()
                    found = True
                    converted_count += 1
                    break

        if not found:
            if verbose:
                print(f"[WARN] Warning: Parameter '{pt_key}' shape {pt_shape} not directly matched. Using model initial weights.")
            mapped_state_dict[pt_key] = pt_tensor

    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mapped_state_dict, out_pt_path)

    if verbose:
        print(f"[OK] Saved PyTorch model checkpoint to: {out_pt_path}")
        print(f"[SUCCESS] Successfully mapped {converted_count}/{len(state_dict)} PyTorch parameters from {h5_path.name}.")

    return mapped_state_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Keras/TensorFlow .h5 weights to PyTorch .pt")
    parser.add_argument("h5_path", type=str, help="Path to input .h5 weight file")
    parser.add_argument("--out_path", type=str, default="audio_ae_checkpoint.pt", help="Output .pt checkpoint path")

    args = parser.parse_args()
    convert_h5_to_pt(args.h5_path, args.out_path)
