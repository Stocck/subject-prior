"""Reproducible real-recording checks. Run from code/, or pass --root."""
import argparse
import json
from pathlib import Path

import numpy as np

from subject_recording import SubjectRecording


def inspect_subject(folder, *, recording=None, audio_nwb_path=None):
    with SubjectRecording.from_folder(folder, recording=recording, audio_nwb_path=audio_nwb_path) as subject:
        signals = {}
        for name, getter, by_event in [('eeg', subject.get_eeg, subject.get_eeg_by_event),
                                        ('audio', subject.get_audio, subject.get_audio_by_event)]:
            sliced = getter(10., 12.)
            event = next(e for e in subject.events if e.event_type == 'word' and e.onset_s > 1 and e.duration_s and e.duration_s > .1)
            delay = -.1 if name == 'eeg' else .1
            trial = by_event(event.event_id, latency_s=delay)
            direct = getter(event.onset_s + delay, event.onset_s + event.duration_s + delay)
            np.testing.assert_array_equal(trial.data, direct.data)
            np.testing.assert_array_equal(trial.timestamps_s, direct.timestamps_s)
            left, right = getter(10., 11.), getter(11., 12.)
            # With clock backsteps, concatenated time windows may change source order.
            np.testing.assert_array_equal(np.sort(np.r_[left.timestamps_s, right.timestamps_s]),
                                          np.sort(sliced.timestamps_s))
            assert np.all((sliced.timestamps_s >= 10.) & (sliced.timestamps_s < 12.))
            signals[name] = dict(shape=list(sliced.data.shape), rate_hz=sliced.sampling_rate_hz,
                                 unit=sliced.unit, timestamps_first_last_s=sliced.timestamps_s[[0,-1]].tolist(),
                                 event_id=event.event_id, label=event.label, latency_s=delay,
                                 trial_shape=list(trial.data.shape), event_equals_direct=True,
                                 adjacent_windows_partition=True)
        checks = subject.sample_onset_checks
        return dict(subject=Path(folder).name, recording=subject.recording_id,
                    source_path=str(subject.source_path), audio_nwb_path=str(subject.audio_nwb_path),
                    channel_count=len(subject.channel_names), channel_names_first=list(subject.channel_names[:5]),
                    matched_contacts=sum(not e.missing for e in subject.electrodes),
                    electrode_count=len(subject.electrodes), coordinate_system=subject.electrodes[0].coordinate_system,
                    coordinate_unit=subject.electrodes[0].unit,
                    time_ranges_s=subject.time_ranges_s, clocks=subject.clock_diagnostics, signals=signals,
                    event_count=len(subject.events), event_examples=[dict(event_id=e.event_id, label=e.label,
                    event_type=e.event_type, onset_s=e.onset_s, duration_s=e.duration_s, sample=e.sample)
                    for e in subject.events[:5]], sample_onset_examples=list(checks[:5]),
                    sample_onset_summary=dict(checked=len(checks),
                    within_one_nominal_sample=sum(c['consistent'] for c in checks),
                    maximum_absolute_lsl_error_s=max(abs(c['error_s']) for c in checks),
                    maximum_absolute_nominal_error_s=max(abs(c['nominal_error_s']) for c in checks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).parent / 'data.nemar.org/nm000371/v1.0.2')
    parser.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-06'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = dict(dataset_version=json.loads((args.root / 'dataset_description.json').read_text()).get('Version'),
                  subjects=[inspect_subject(args.root / s) for s in args.subjects])
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + '\n')
    else:
        print(text)


if __name__ == '__main__':
    main()
