#!/usr/bin/env python3
"""Inspect an HDF5 file to identify possible raw-audio datasets and timing metadata.

This script does not modify the file and does not load complete datasets into RAM.
Run: python inspect_h5_audio.py path/to/audio.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np

RATE_KEYS = {
    "rate", "sampling_rate", "sample_rate", "samplingfrequency",
    "sampling_frequency", "samplefrequency", "fs", "audio_rate",
}
TIME_KEYS = {
    "starting_time", "start_time", "timestamps", "time", "sync", "clock",
}


def _short(value, limit: int = 180) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.size > 12:
            value = f"array(shape={value.shape}, dtype={value.dtype})"
        else:
            value = value.tolist()
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _attrs(obj) -> list[str]:
    lines = []
    for key in sorted(obj.attrs.keys()):
        value = obj.attrs[key]
        mark = " [RATE?]" if key.lower() in RATE_KEYS else " [TIME?]" if key.lower() in TIME_KEYS else ""
        lines.append(f"    @{key}{mark} = {_short(value)}")
    return lines


def inspect(path: Path) -> int:
    if not path.is_file():
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        return 2

    print(f"FILE: {path} ({path.stat().st_size:,} bytes)")
    print("NOTE: .h5 is only the container format; the dataset path and sampling rate must be identified.")

    with h5py.File(path, "r") as h5:
        print("\nROOT ATTRIBUTES:")
        root_attrs = _attrs(h5)
        print("\n".join(root_attrs) if root_attrs else "    (none)")

        datasets = []

        def visit(name, obj):
            if isinstance(obj, h5py.Group):
                print(f"\nGROUP /{name}/")
                group_attrs = _attrs(obj)
                print("\n".join(group_attrs) if group_attrs else "    (no attributes)")
            elif isinstance(obj, h5py.Dataset):
                datasets.append((name, obj.shape, obj.dtype, obj))
                print(f"\nDATASET /{name}  shape={obj.shape}  dtype={obj.dtype}  chunks={obj.chunks}")
                attrs = _attrs(obj)
                print("\n".join(attrs) if attrs else "    (no attributes)")
                if np.issubdtype(obj.dtype, np.number) and obj.size:
                    # Read only a small sample; avoid loading large recordings.
                    if obj.ndim == 0:
                        sample = np.asarray(obj[()]).reshape(-1)
                    elif obj.ndim == 1:
                        sample = np.asarray(obj[: min(2048, obj.shape[0])]).reshape(-1)
                    else:
                        slices = tuple(slice(0, min(8, n)) for n in obj.shape)
                        sample = np.asarray(obj[slices]).reshape(-1)
                    sample = sample[np.isfinite(sample)] if np.issubdtype(sample.dtype, np.floating) else sample
                    if sample.size:
                        print(f"    sample stats: min={sample.min():.6g}, max={sample.max():.6g}, mean={sample.mean():.6g}")

        h5.visititems(visit)

    print("\nSUMMARY:")
    print(f"  Numeric/data datasets found: {len(datasets)}")
    candidates = []
    for name, shape, dtype, _ in datasets:
        if not np.issubdtype(dtype, np.number) or len(shape) not in (1, 2):
            continue
        # Plausible waveform arrays are 1-D or 2-D with at least one substantial axis.
        if any(dim >= 4096 for dim in shape):
            candidates.append((name, shape, dtype))
    if candidates:
        print("  Potential waveform candidates (not automatically assumed to be audio):")
        for name, shape, dtype in candidates:
            print(f"    /{name}: shape={shape}, dtype={dtype}")
    else:
        print("  No obvious 1-D/2-D long waveform candidates found.")
    print("\nSend this output to identify the correct dataset path, sample rate, and time base.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5_path", type=Path, help="Path to the HDF5 audio/data file")
    args = parser.parse_args()
    try:
        return inspect(args.h5_path)
    except OSError as exc:
        print(f"ERROR: could not read HDF5 file: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
