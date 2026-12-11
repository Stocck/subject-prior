#!/usr/bin/env python3
"""Diagnose EEG/Audio ranges after converting both to the common recording clock.

Run from the project directory:
    python3 diagnose_recording.py --config config.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from speech_decoding.io.subject_recording import SubjectRecording  # noqa: E402


def describe_timestamp_steps(stream) -> None:
    if stream is None or stream.timestamps is None:
        return
    expected = 1.0 / stream.rate
    nonpositive = 0
    small_positive = 0
    large_positive = 0
    min_positive = float("inf")
    max_positive = 0.0
    previous = None
    first_bad = []
    chunk_size = 16384
    for left in range(0, len(stream.timestamps), chunk_size):
        values = np.asarray(stream.timestamps[left:left + chunk_size], dtype=np.float64)
        if values.size == 0:
            continue
        diffs = np.diff(values)
        if previous is not None:
            diffs = np.concatenate(([values[0] - previous], diffs))
        bad = np.flatnonzero(diffs <= 0)
        nonpositive += int(bad.size)
        if len(first_bad) < 10:
            first_bad.extend((left + int(i)) for i in bad[:10 - len(first_bad)])
        positive = diffs[diffs > 0]
        if positive.size:
            min_positive = min(min_positive, float(positive.min()))
            max_positive = max(max_positive, float(positive.max()))
            small_positive += int(np.count_nonzero(positive < 0.5 * expected))
            large_positive += int(np.count_nonzero(positive > 1.5 * expected))
        previous = float(values[-1])

    print("    timestamp step QA:")
    print(f"      expected step        : {expected * 1e6:.3f} us ({stream.rate:.6g} Hz)")
    print(f"      non-positive steps   : {nonpositive}")
    print(f"      positive < 0.5 step  : {small_positive}")
    print(f"      positive > 1.5 step  : {large_positive}")
    if np.isfinite(min_positive):
        print(f"      min positive step    : {min_positive * 1e6:.3f} us")
        print(f"      max positive step    : {max_positive * 1e6:.3f} us")
    if first_bad:
        print(f"      first anomaly indices: {first_bad}")


def describe_stream(name: str, stream, origin: float) -> None:
    if stream is None:
        print(f"  {name}: MISSING")
        return
    start = stream.lower - origin
    end = stream.end - origin
    print(f"  {name}:")
    print(f"    samples          : {len(stream.data):,}")
    print(f"    shape            : {tuple(stream.data.shape)}")
    print(f"    sample rate      : {stream.rate:.9g} Hz")
    print(f"    uses timestamps  : {stream.timestamps is not None}")
    print(f"    raw start        : {stream.raw_start:.9f} s")
    print(f"    clock offset used: {stream.clock_offset_s:.9f} s")
    print(f"    normalized start : {stream.start:.9f} s")
    print(f"    relative range   : [{start:.9f}, {end:.9f}) s")
    print(f"    duration         : {end - start:.9f} s")
    print(f"    timestamp backsteps: {stream.backsteps}")
    describe_timestamp_steps(stream)


def count_windows(start: float, end: float, window_s: float, step_s: float) -> int:
    if not np.isfinite([start, end]).all() or end - start < window_s:
        return 0
    return len(np.arange(start, end - window_s, step_s))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--subject_id", default=None)
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    root = Path(args.data_path or config.get("data_path", "./data")).expanduser()
    subject_id = args.subject_id or config.get("subject_id", "sub-01")
    folder = root / subject_id if (root / subject_id).is_dir() else root

    print(f"[CONFIG] {config_path}")
    print(f"[DATA] configured root : {root.resolve()}")
    print(f"[DATA] subject folder  : {folder.resolve()}")
    print(f"[DATA] folder exists   : {folder.is_dir()}")
    if not folder.is_dir():
        return 2

    rec = SubjectRecording.from_folder(folder, load_audio=True)
    try:
        print(f"[RECORDING] id         : {rec.recording_id}")
        print(f"[RECORDING] source     : {rec.source_path}")
        print(f"[RECORDING] channels   : {len(rec.channel_names)}")
        print(f"[RECORDING] common origin: {rec._origin:.9f} s")
        if rec._paired_nwb_eeg_clock_origin_s is not None:
            print("[CLOCK ALIGNMENT]")
            print(f"  matched NWB-iEEG raw origin: {rec._paired_nwb_eeg_clock_origin_s:.9f} s")
            print(f"  offset applied to Audio    : {rec._audio_clock_offset_s:.9f} s")
            print("  basis: the matched NWB-iEEG was sample-wise verified against the BrainVision iEEG.")
        print("[STREAMS]")
        describe_stream("iEEG", rec._eeg, rec._origin)
        describe_stream("Audio", rec._audio, rec._origin)

        ranges = rec.time_ranges_s
        print("[TIME RANGES - COMMON CLOCK]")
        for name, (start, end) in ranges.items():
            print(f"  {name:5s}: [{start:.9f}, {end:.9f}) s; duration={end-start:.9f} s")

        if "eeg" not in ranges:
            print("[FATAL] EEG time range is unavailable")
            return 3
        if "audio" not in ranges:
            print("[FATAL] Audio stream is absent; EEG-to-speech training is not possible.")
            return 4

        common_start = max(r[0] for r in ranges.values())
        common_end = min(r[1] for r in ranges.values())
        print(f"[OVERLAP] start={common_start:.9f} s, end={common_end:.9f} s, duration={common_end-common_start:.9f} s")

        old_start, old_end = common_start + 0.001, common_end - 0.001
        old_n = count_windows(old_start, old_end, 1.0, 0.5)
        print(f"[OLD TRAINER] 1.0 s windows / 0.5 s step: {old_n}")

        context_s = (33 + 33 - 2) / 100.0
        new_start, new_end = common_start + context_s + 0.001, common_end - 0.001
        new_n = count_windows(new_start, new_end, 1.0, 0.5)
        print(f"[FIXED TRAINER] with {context_s:.3f} s EEG context: {new_n}")

        if common_end <= common_start:
            print("[DIAGNOSIS] Even after clock rebasing, EEG/audio do not overlap. The paired NWB clock origin or recording pairing needs investigation; do not guess an offset.")
            return 5
        if rec._audio is not None and rec._audio.backsteps:
            print("[WARNING] Audio timestamps are not strictly increasing. Review timestamp step QA above before treating the sample clock as clean.")
        if new_n == 0:
            print("[DIAGNOSIS] Common interval is still too short for the corrected 1-second target + causal EEG context.")
            return 6
        print("[DIAGNOSIS] Clock ranges overlap and the corrected trainer can build windows. Timestamp quality still needs review if anomalies are reported.")
        return 0
    finally:
        rec.close()


if __name__ == "__main__":
    raise SystemExit(main())
