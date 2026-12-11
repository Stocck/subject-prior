from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
from typing import Any, Dict, List
import numpy as np

from speech_decoding.io.subject_recording import SubjectRecording


def is_subject_dir(path: Path) -> bool:
    """Check if a path is a valid BIDS subject directory (e.g., sub-01, sub-02)."""
    if not path.is_dir():
        return False
    return bool(re.match(r"^sub-[a-zA-Z0-9]+$", path.name))


def get_single_subject_stats(sub_dir: Path) -> Dict[str, Any]:
    """Extract statistics for a single subject folder using SubjectRecording."""
    stats: Dict[str, Any] = {
        "subject_id": sub_dir.name,
        "valid": False,
        "error": None,
        "recordings": [],
        "total_channels": 0,
        "good_channels": 0,
        "electrodes_with_3d_coords": 0,
        "ieeg_rate_hz": None,
        "duration_s": 0.0,
        "has_audio": False,
        "total_events": 0,
        "event_label_counts": {},
        "num_classes": 0,
        "class_imbalance_ratio": 1.0,
        "class_counts_mean": 0.0,
        "class_counts_std": 0.0,
        "class_counts_min": 0,
        "class_counts_max": 0,
    }

    try:
        with SubjectRecording.from_folder(sub_dir, load_audio=True) as rec:
            stats["valid"] = True
            stats["recordings"].append(rec.recording_id)
            stats["total_channels"] = len(rec.channel_names)
            
            good_ch = sum(1 for c in rec.channels if c.get("status", "good") in ("good", None, "", "n/a"))
            stats["good_channels"] = good_ch
            
            coords_3d = sum(1 for el in rec.electrodes if not el.missing)
            stats["electrodes_with_3d_coords"] = coords_3d
            
            ranges = rec.time_ranges_s
            if "eeg" in ranges:
                eeg_range = ranges["eeg"]
                stats["duration_s"] = float(eeg_range[1] - eeg_range[0])
            
            stats["ieeg_rate_hz"] = rec._eeg.rate if hasattr(rec, "_eeg") and rec._eeg else None
            stats["has_audio"] = rec._audio is not None if hasattr(rec, "_audio") else False
            
            stats["total_events"] = len(rec.events)
            raw_labels = [e.label for e in rec.events if e.label]
            counts = dict(Counter(raw_labels))
            stats["event_label_counts"] = counts
            stats["num_classes"] = len(counts)

            if counts:
                vals = list(counts.values())
                stats["class_counts_min"] = int(np.min(vals))
                stats["class_counts_max"] = int(np.max(vals))
                stats["class_counts_mean"] = float(np.mean(vals))
                stats["class_counts_std"] = float(np.std(vals))
                stats["class_imbalance_ratio"] = float(stats["class_counts_max"] / max(stats["class_counts_min"], 1))

    except Exception as e:
        stats["error"] = str(e)

    return stats


def compute_split_statistics(total_events: int, total_duration_s: float, per_subject_events: List[int]) -> Dict[str, Any]:
    """Compute dataset split breakdowns for 7:2:1 and 6:2:2 ratios."""
    # 7:2:1 Split
    train_70_events = int(round(total_events * 0.70))
    val_20_events = int(round(total_events * 0.20))
    test_10_events = total_events - train_70_events - val_20_events
    
    # 6:2:2 Split
    train_60_events = int(round(total_events * 0.60))
    val_20_events_b = int(round(total_events * 0.20))
    test_20_events = total_events - train_60_events - val_20_events_b

    subject_splits_721 = [
        {
            "train": int(round(n * 0.70)),
            "val": int(round(n * 0.20)),
            "test": n - int(round(n * 0.70)) - int(round(n * 0.20)),
        }
        for n in per_subject_events
    ]

    subject_splits_622 = [
        {
            "train": int(round(n * 0.60)),
            "val": int(round(n * 0.20)),
            "test": n - int(round(n * 0.60)) - int(round(n * 0.20)),
        }
        for n in per_subject_events
    ]

    return {
        "split_7_2_1": {
            "ratio": "70% Train / 20% Val / 10% Test",
            "train_events": train_70_events,
            "val_events": val_20_events,
            "test_events": test_10_events,
            "train_duration_min": round((total_duration_s * 0.70) / 60.0, 2),
            "val_duration_min": round((total_duration_s * 0.20) / 60.0, 2),
            "test_duration_min": round((total_duration_s * 0.10) / 60.0, 2),
            "per_subject_mean_events": {
                "train": float(np.mean([s["train"] for s in subject_splits_721])),
                "val": float(np.mean([s["val"] for s in subject_splits_721])),
                "test": float(np.mean([s["test"] for s in subject_splits_721])),
            },
        },
        "split_6_2_2": {
            "ratio": "60% Train / 20% Val / 20% Test",
            "train_events": train_60_events,
            "val_events": val_20_events_b,
            "test_events": test_20_events,
            "train_duration_min": round((total_duration_s * 0.60) / 60.0, 2),
            "val_duration_min": round((total_duration_s * 0.20) / 60.0, 2),
            "test_duration_min": round((total_duration_s * 0.20) / 60.0, 2),
            "per_subject_mean_events": {
                "train": float(np.mean([s["train"] for s in subject_splits_622])),
                "val": float(np.mean([s["val"] for s in subject_splits_622])),
                "test": float(np.mean([s["test"] for s in subject_splits_622])),
            },
        },
    }


def compute_dataset_statistics(data_root: str | Path, verbose: bool = True) -> Dict[str, Any]:
    """Scan dataset root directory, filter sub-XX folders, and compute comprehensive statistics."""
    root = Path(data_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root directory not found: {root}")

    subject_dirs = sorted([p for p in root.iterdir() if is_subject_dir(p)])
    ignored_folders = [p.name for p in root.iterdir() if p.is_dir() and not is_subject_dir(p)]

    if not subject_dirs:
        print(f"[WARN] Warning: No subject folders (matching 'sub-*') found in {root}")
        return {"total_subjects": 0, "subject_stats": []}

    subject_results = [get_single_subject_stats(sub_dir) for sub_dir in subject_dirs]
    valid_results = [s for s in subject_results if s["valid"]]

    total_subjects = len(subject_dirs)
    valid_subjects = len(valid_results)

    total_duration_s = sum(s["duration_s"] for s in valid_results)
    total_events = sum(s["total_events"] for s in valid_results)
    total_electrodes_3d = sum(s["electrodes_with_3d_coords"] for s in valid_results)

    all_channels = [s["total_channels"] for s in valid_results] if valid_results else [0]
    
    # Global class distribution aggregation
    overall_class_counts: Counter = Counter()
    for s in valid_results:
        overall_class_counts.update(s["event_label_counts"])

    unique_classes = len(overall_class_counts)
    class_vals = list(overall_class_counts.values()) if overall_class_counts else [0]
    
    global_class_stats = {
        "num_classes": unique_classes,
        "total_occurrences": sum(class_vals),
        "min_per_class": int(np.min(class_vals)),
        "max_per_class": int(np.max(class_vals)),
        "mean_per_class": float(np.mean(class_vals)),
        "std_per_class": float(np.std(class_vals)),
        "imbalance_ratio": float(np.max(class_vals) / max(np.min(class_vals), 1)),
    }

    # Data split calculations (7:2:1 vs 6:2:2)
    per_subject_events = [s["total_events"] for s in valid_results]
    splits_info = compute_split_statistics(total_events, total_duration_s, per_subject_events)

    summary = {
        "dataset_root": str(root),
        "total_subject_folders_found": total_subjects,
        "valid_subjects_processed": valid_subjects,
        "ignored_directories": ignored_folders,
        "total_duration_minutes": round(total_duration_s / 60.0, 2),
        "total_duration_hours": round(total_duration_s / 3600.0, 2),
        "total_speech_events": total_events,
        "total_electrodes_with_3d_coords": total_electrodes_3d,
        "channels_per_subject_mean": float(np.mean(all_channels)),
        "channels_per_subject_std": float(np.std(all_channels)),
        "global_class_stats": global_class_stats,
        "data_splits": splits_info,
        "subject_details": subject_results,
    }

    if verbose:
        print("=" * 85)
        print(f"[STATS] COMPREHENSIVE DATASET & CLASS STATISTICS SUMMARY | {root.name}")
        print("=" * 85)
        print(f"[FILES] Subjects Found         : {valid_subjects} / {total_subjects} (Ignored {len(ignored_folders)} non-subject dirs)")
        print(f"[TIME] Total iEEG Duration    : {summary['total_duration_minutes']} min ({summary['total_duration_hours']} hours)")
        print(f"[ELECTRODES] Total 3D Electrodes   : {total_electrodes_3d}")
        print(f"[EVENTS] Total Speech Events    : {total_events}")
        print(f"[CHANNELS] Channels per Subject    : {summary['channels_per_subject_mean']:.1f} +/- {summary['channels_per_subject_std']:.1f}")
        print("-" * 85)
        print("[CLASSES]  CLASS DISTRIBUTION & BALANCE (КЛАССЫ И БАЛАНСИРОВКА)")
        print("-" * 85)
        print(f"   - Total Unique Classes : {global_class_stats['num_classes']}")
        print(f"   - Min / Max per Class  : {global_class_stats['min_per_class']} / {global_class_stats['max_per_class']}")
        print(f"   - Mean +/- Std per Class : {global_class_stats['mean_per_class']:.2f} +/- {global_class_stats['std_per_class']:.2f}")
        print(f"   - Imbalance Ratio      : {global_class_stats['imbalance_ratio']:.2f}x (Max count / Min count)")
        
        print("-" * 85)
        print("[SPLITS] DATA SPLIT RATIOS COMPARISON (СРАВНЕНИЕ ДЕЛЕНИЯ 7:2:1 и 6:2:2)")
        print("-" * 85)
        s7 = splits_info["split_7_2_1"]
        s6 = splits_info["split_6_2_2"]
        print(f"   Option A [7:2:1] (70% Train / 20% Val / 10% Test):")
        print(f"      - Events   : Train = {s7['train_events']} ({s7['train_duration_min']}m) | Val = {s7['val_events']} ({s7['val_duration_min']}m) | Test = {s7['test_events']} ({s7['test_duration_min']}m)")
        print(f"      - Per Subj : Train ~ {s7['per_subject_mean_events']['train']:.0f} ev | Val ~ {s7['per_subject_mean_events']['val']:.0f} ev | Test ~ {s7['per_subject_mean_events']['test']:.0f} ev (~30 sec)")
        
        print(f"   Option B [6:2:2] (60% Train / 20% Val / 20% Test):")
        print(f"      - Events   : Train = {s6['train_events']} ({s6['train_duration_min']}m) | Val = {s6['val_events']} ({s6['val_duration_min']}m) | Test = {s6['test_events']} ({s6['test_duration_min']}m)")
        print(f"      - Per Subj : Train ~ {s6['per_subject_mean_events']['train']:.0f} ev | Val ~ {s6['per_subject_mean_events']['val']:.0f} ev | Test ~ {s6['per_subject_mean_events']['test']:.0f} ev (~1.0 min)")

        print("-" * 85)
        print(f"{'Subject':<10} | {'Channels':<8} | {'3D MNI':<8} | {'Events':<7} | {'Classes':<8} | {'Imbalance':<10} | {'Split 7:2:1 (Tr/Val/Tst)':<22}")
        print("-" * 85)
        for s in subject_results:
            if s["valid"]:
                counts = s["event_label_counts"]
                n_cls = s["num_classes"]
                imb = f"{s['class_imbalance_ratio']:.1f}x" if n_cls > 0 else "N/A"
                tr = int(round(s['total_events'] * 0.70))
                va = int(round(s['total_events'] * 0.20))
                te = s['total_events'] - tr - va
                split_str = f"{tr} / {va} / {te}"
                print(f"{s['subject_id']:<10} | {s['total_channels']:<8} | {s['electrodes_with_3d_coords']:<8} | {s['total_events']:<7} | {n_cls:<8} | {imb:<10} | {split_str:<22}")
            else:
                print(f"{s['subject_id']:<10} | {'N/A':<8} | {'N/A':<8} | {'N/A':<7} | {'N/A':<8} | {'N/A':<10} | {'ERROR':<22}")
        print("=" * 85)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract subject, class, and split statistics from BIDS sEEG dataset.")
    parser.add_argument("data_root", type=str, help="Path to main dataset folder containing sub-01, sub-02, etc.")
    args = parser.parse_args()

    compute_dataset_statistics(args.data_root)
