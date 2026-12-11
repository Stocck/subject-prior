"""Multi-recording PyTorch datasets with explicit temporal split boundaries.

No signal processing is implicit. Windows are half-open in the native recording
clock; stream latencies shift the whole window. See dataset_report.md for the
split manifest, coordinate override and batch schemas.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from subject_recording import SubjectRecording


SPLITS = ('train', 'validation', 'test')


def _intervals(values):
    """Validate and union intervals, merging touching blocks."""
    result = []
    for value in sorted(tuple(map(float, pair)) for pair in values):
        if len(value) != 2 or not np.isfinite(value).all() or value[0] >= value[1]:
            raise ValueError(f'Expected finite interval start < end, got {value}')
        if result and value[0] <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], value[1]))
        else:
            result.append(value)
    return tuple(result)


def _intersect(first, second):
    return _intervals((max(a, c), min(b, d)) for a, b in first for c, d in second
                      if max(a, c) < min(b, d))


def _subtract(blocks, forbidden):
    for c, d in forbidden:
        pieces = []
        for a, b in blocks:
            if d <= a or c >= b:
                pieces.append((a, b))
            else:
                if a < c:
                    pieces.append((a, c))
                if d < b:
                    pieces.append((d, b))
        blocks = tuple(pieces)
    return blocks


def _contains(blocks, start, end):
    return any(a <= start and end <= b for a, b in blocks)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


@dataclass(frozen=True)
class Trial:
    subject_id: str
    recording_id: str
    event_id: str
    label: str
    event_type: str | None
    start_s: float
    end_s: float
    window_s: tuple[float, float]
    boundary_source: str
    duration_s: float


@dataclass
class _Recording:
    subject_id: str
    recording_id: str
    folder: str
    options: dict
    channel_names: tuple
    channels: tuple
    electrodes: tuple
    positions: torch.Tensor
    coordinate_mask: torch.Tensor
    coordinate_system: tuple
    coordinate_unit: tuple
    ranges: dict
    split_blocks: dict


def _coordinates(subject_id, recording, overrides):
    spec = overrides.get(subject_id) if overrides is not None else None
    if spec is not None:
        if not isinstance(spec, Mapping) or 'positions' not in spec:
            raise ValueError('Coordinate override requires positions={channel_name: (x,y,z)}, '
                             'coordinate_system and unit')
        if 'coordinate_system' not in spec or 'unit' not in spec:
            raise ValueError('Coordinate override requires explicit coordinate_system and unit (or None)')
        positions = spec['positions']
        if not isinstance(positions, Mapping):
            raise ValueError('positions must be a mapping by contact/channel name')
    xyz, systems, units = [], [], []
    for electrode in recording.electrodes:
        if spec is None:
            value = (electrode.x, electrode.y, electrode.z)
            system, unit = electrode.coordinate_system, electrode.unit
        else:
            # Never derive a bipolar midpoint from two monopolar contacts.
            # An explicitly supplied bipolar channel position is allowed by name.
            value = positions.get(electrode.channel_name, (None, None, None))
            if value is None:
                value = (None, None, None)
            system, unit = spec['coordinate_system'], spec['unit']
        if len(value) != 3:
            raise ValueError(f'Expected 3 coordinates for {subject_id}/{electrode.channel_name}')
        xyz.append([float(v) if v is not None else float('nan') for v in value])
        systems.append(system)
        units.append(unit)
    values = torch.tensor(xyz, dtype=torch.float64)
    mask = torch.isfinite(values).all(dim=1)
    # Invalid channels are zero-filled, with a separate availability mask.
    values[~mask] = 0
    return values, mask, tuple(systems), tuple(units)


class IEEGDataset(Dataset):
    """A trial index or deterministic epoch-specific continuous train windows.

    ``split_intervals`` maps full recording IDs to dictionaries containing train,
    validation and/or test intervals in seconds. Validation/test are subtracted
    from train, including stream latency margins. Unlisted splits are empty.
    Alternatively ``recording_splits`` assigns entire records to named splits.
    With neither argument all supplied records belong wholly to train.

    ``speech_intervals_by_recording[recording_id][event_id] = (start, end)``
    supplies actual speech boundaries, taking precedence over screen events.
    ``window_s`` is relative to the chosen onset. Without it, the full chosen
    event duration is used. Durations without positive extent require a window.

    ``recording_options`` maps IDs to extra SubjectRecording.from_folder kwargs,
    e.g. audio_nwb_path. All discovered recordings are indexed in sorted order.
    No open handles survive indexing; readers are cached lazily per process.
    """

    def __init__(self, subject_dirs, *, split='train', include_audio=False,
                 pretraining=False, pretrain_sampling='labeled', samples_per_epoch=None,
                 split_intervals=None, recording_splits=None, window_s=None,
                 eeg_latency_s=0., audio_latency_s=0., seed=0,
                 electrode_positions_by_subject=None, speech_intervals_by_recording=None,
                 recording_options=None, event_types=('word', 'speech', 'utterance'),
                 log_mel_transform=None, max_open_recordings=2):
        super().__init__()
        if split not in SPLITS:
            raise ValueError(f'split must be one of {SPLITS}')
        if pretrain_sampling not in ('labeled', 'continuous'):
            raise ValueError('pretrain_sampling must be labeled or continuous')
        if pretrain_sampling == 'continuous' and (not pretraining or split != 'train'):
            raise ValueError('continuous requires pretraining=True and split=train')
        if split_intervals is not None and recording_splits is not None:
            raise ValueError('Use either split_intervals or recording_splits')
        if samples_per_epoch is not None and pretrain_sampling != 'continuous':
            raise ValueError('samples_per_epoch applies only to continuous pretraining')
        if log_mel_transform is not None and not include_audio:
            raise ValueError('log_mel_transform requires include_audio=True')
        if not np.isfinite([eeg_latency_s, audio_latency_s]).all():
            raise ValueError('Latencies must be finite')
        if window_s is not None:
            window_s = tuple(map(float, window_s))
            if len(window_s) != 2 or not np.isfinite(window_s).all() or window_s[0] >= window_s[1]:
                raise ValueError('window_s requires finite left < right')
        self.split, self.include_audio = split, bool(include_audio)
        self.pretraining, self.pretrain_sampling = bool(pretraining), pretrain_sampling
        self.seed, self.epoch = _integer(seed, 'seed'), 0
        self.max_open_recordings = _integer(max_open_recordings, 'max_open_recordings', 1)
        self.eeg_latency_s, self.audio_latency_s = float(eeg_latency_s), float(audio_latency_s)
        self.log_mel_transform = log_mel_transform
        self._recordings, self._pid = OrderedDict(), None
        self.recordings, self.excluded_trials = {}, []
        index, train_index = [], []
        dirs = list(subject_dirs)
        if not dirs:
            raise ValueError('subject_dirs must not be empty')
        manifest = split_intervals if split_intervals is not None else recording_splits
        for folder in dirs:
            folder = Path(folder).resolve()
            directory = folder / 'ieeg' if (folder / 'ieeg').is_dir() else folder
            paths = sorted([*directory.glob('*_ieeg.nwb'), *directory.glob('*_ieeg.vhdr')])
            if not paths:
                raise FileNotFoundError(f'No recordings found in {folder}')
            for path in paths:
                rid = path.name.rsplit('_ieeg.', 1)[0]
                sid = rid.split('_')[0]
                if rid in self.recordings:
                    raise ValueError(f'Duplicate/ambiguous recording: {rid}')
                options = dict((recording_options or {}).get(rid, {}))
                if 'recording' in options or 'load_audio' in options:
                    raise ValueError('recording_options cannot override recording or load_audio')
                options.update(recording=rid, load_audio=self.include_audio)
                with SubjectRecording.from_folder(folder, **options) as subject:
                    ranges = subject.time_ranges_s
                    if self.include_audio and 'audio' not in ranges:
                        raise ValueError(f'{rid}: audio requested but unavailable; pass recording_options with audio_nwb_path')
                    if manifest is not None and rid not in manifest:
                        raise ValueError(f'Split assignment missing for {rid}; specify it explicitly')
                    if split_intervals is not None:
                        entry = split_intervals[rid]
                        if set(entry) - set(SPLITS):
                            raise ValueError(f'{rid}: unknown split names: {set(entry)-set(SPLITS)}')
                        blocks = {name: _intervals(entry.get(name, ())) for name in SPLITS}
                        if _intersect(blocks['validation'], blocks['test']):
                            raise ValueError(f'{rid}: validation and test intervals overlap')
                        blocks['train'] = _subtract(blocks['train'], _intervals((*blocks['validation'], *blocks['test'])))
                    else:
                        assigned = recording_splits[rid] if recording_splits is not None else 'train'
                        if assigned not in SPLITS:
                            raise ValueError(f'{rid}: invalid split {assigned}')
                        blocks = {name: (ranges['eeg'],) if name == assigned else () for name in SPLITS}
                    # Both base windows and each shifted stream must stay inside
                    # the same split, and within native stream coverage.
                    permitted = {}
                    streams = [('eeg', self.eeg_latency_s)]
                    if self.include_audio:
                        streams.append(('audio', self.audio_latency_s))
                    for name, intervals in blocks.items():
                        valid = intervals
                        for stream, latency in streams:
                            shifted = tuple((a-latency, b-latency) for a,b in intervals)
                            coverage = (tuple(v-latency for v in ranges[stream]),)
                            valid = _intersect(valid, _intersect(shifted, coverage))
                        permitted[name] = valid
                    coords = _coordinates(sid, subject, electrode_positions_by_subject)
                    channels = {c['name']: c for c in subject.channels}
                    info = _Recording(sid, rid, str(folder), options, subject.channel_names,
                                      tuple(channels[n] for n in subject.channel_names), subject.electrodes,
                                      *coords, ranges, permitted)
                    self.recordings[rid] = info
                    speech = (speech_intervals_by_recording or {}).get(rid, {})
                    known = {e.event_id for e in subject.events}
                    if set(speech) - known:
                        raise ValueError(f'{rid}: speech boundaries reference unknown event IDs: {set(speech)-known}')
                    for event in subject.events:
                        if event.event_type not in event_types:
                            continue
                        if event.event_id in speech:
                            left, right = tuple(map(float, speech[event.event_id]))
                            requested_duration = right-left
                            if not np.isfinite([left,right]).all() or left >= right:
                                raise ValueError(f'{rid}/{event.event_id}: invalid speech boundaries')
                            relative = (left-event.onset_s, right-event.onset_s) if window_s is None else (
                                left+window_s[0]-event.onset_s, left+window_s[1]-event.onset_s)
                            source = 'speech_annotation'
                        else:
                            relative, source = window_s, 'event_annotation'
                            requested_duration = event.duration_s
                        try:
                            left, right = subject.event_window(event.event_id, window_s=relative)
                        except ValueError as exc:
                            raise ValueError(f'{rid}/{event.event_id}: {exc}') from exc
                        relative = (left-event.onset_s, right-event.onset_s)
                        if window_s is not None:
                            requested_duration = window_s[1]-window_s[0]
                        trial = Trial(sid,rid,event.event_id,event.label,event.event_type,left,right,relative,source,requested_duration)
                        # Use exactly the arithmetic of the by-event reader for
                        # boundary checks, including independent signed latencies.
                        membership = {}
                        for name in SPLITS:
                            admissible = _contains(blocks[name],left,right)
                            for stream,latency in streams:
                                a,b = subject.event_window(event.event_id,window_s=relative,latency_s=latency)
                                admissible = admissible and _contains(blocks[name],a,b) and _contains((ranges[stream],),a,b)
                            membership[name] = admissible
                        if membership['train']:
                            train_index.append(trial)
                        if membership[split]:
                            index.append(trial)
                        else:
                            self.excluded_trials.append(dict(recording_id=rid,event_id=event.event_id,
                                reason=f'Window [{left}, {right}) and shifted streams not contained in {split}',
                                allowed_blocks=permitted[split]))
        if manifest is not None and set(manifest) - set(self.recordings):
            raise ValueError(f'Manifest has unknown recordings: {set(manifest)-set(self.recordings)}')
        self.index = tuple(index)
        self.train_index = tuple(train_index)
        self.duration_distribution_s = tuple(t.duration_s for t in train_index)
        self._choices = {}
        if self.pretrain_sampling == 'continuous':
            if not train_index:
                raise ValueError('No valid labeled train trials for the duration distribution; '
                                 'check split boundaries, window_s and stream latencies')
            self.samples_per_epoch = len(train_index) if samples_per_epoch is None else _integer(
                samples_per_epoch, 'samples_per_epoch', 1)
            for duration in sorted(set(self.duration_distribution_s)):
                candidates, weights, exact = [], [], []
                for rid, info in self.recordings.items():
                    for a,b in info.split_blocks['train']:
                        latest = b-duration
                        # Use the same addition as the eventual read, including
                        # exact-fit decimal bounds affected by floating arithmetic.
                        if latest < a and a+duration <= b:
                            latest = a
                        if latest+duration > b:
                            latest = float(np.nextafter(latest,-np.inf))
                        width = latest-a
                        if width > 0:
                            candidates.append((rid,a,latest))
                            weights.append(width)
                        elif width == 0 and a+duration <= b:
                            exact.append((rid,a,a))
                if candidates:
                    probabilities = np.array(weights, dtype=float)
                    probabilities /= probabilities.sum()
                elif exact:
                    # An isolated exact-fit start has zero Lebesgue measure;
                    # use a discrete uniform choice only if no positive range exists.
                    candidates = exact
                    probabilities = np.full(len(exact), 1/len(exact))
                else:
                    detail = {rid: info.split_blocks['train'] for rid,info in self.recordings.items()}
                    raise ValueError(f'No admissible train start for duration={duration}; blocks={detail}; '
                                     f'latencies EEG/audio={self.eeg_latency_s}/{self.audio_latency_s}')
                self._choices[duration] = (candidates, probabilities)
        else:
            self.samples_per_epoch = len(self.index)

    def __len__(self):
        return self.samples_per_epoch

    def set_epoch(self, epoch):
        self.epoch = _integer(epoch, 'epoch')

    def _reader(self, rid):
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid
        if rid not in self._recordings:
            if len(self._recordings) >= self.max_open_recordings:
                _, old = self._recordings.popitem(last=False)
                old.close()
            info = self.recordings[rid]
            self._recordings[rid] = SubjectRecording.from_folder(info.folder, **info.options)
        self._recordings.move_to_end(rid)
        return self._recordings[rid]

    def __getitem__(self, key):
        # Epoch travels with the index through the multiprocessing queue, so even
        # persistent workers observe it without sharing file handles or RNG state.
        epoch, index = key if isinstance(key, tuple) else (self.epoch, key)
        epoch = _integer(epoch, 'epoch')
        index = _integer(index, 'index')
        if index >= len(self):
            raise IndexError(index)
        trial = None
        if self.pretrain_sampling == 'continuous':
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, index]))
            duration = self.duration_distribution_s[int(rng.integers(len(self.duration_distribution_s)))]
            choices, probabilities = self._choices[duration]
            rid, a,b = choices[int(rng.choice(len(choices), p=probabilities))]
            start = float(rng.uniform(a,b)) if a < b else a
            end = start + duration
        else:
            trial = self.index[index]
            rid, start, end = trial.recording_id, trial.start_s, trial.end_s
            duration = trial.duration_s
        info, reader = self.recordings[rid], self._reader(rid)
        eeg_window = ((start+self.eeg_latency_s, end+self.eeg_latency_s) if trial is None else
                      reader.event_window(trial.event_id,window_s=trial.window_s,latency_s=self.eeg_latency_s))
        if trial is None:
            eeg = reader.get_eeg(*eeg_window)
        else:
            eeg = reader.get_eeg_by_event(trial.event_id, window_s=trial.window_s, latency_s=self.eeg_latency_s)
        sample = dict(index=index, epoch=epoch, subject_id=info.subject_id, recording_id=rid,
                      start_s=start, end_s=end, duration_s=duration, eeg_window_s=eeg_window,
                      eeg=torch.as_tensor(eeg.data.copy(), dtype=torch.float32),
                      eeg_timestamps_s=torch.as_tensor(eeg.timestamps_s.copy(), dtype=torch.float64),
                      eeg_sampling_rate_hz=eeg.sampling_rate_hz, eeg_unit=eeg.unit,
                      channel_names=info.channel_names, channel_metadata=info.channels,
                      electrode_metadata=info.electrodes,
                      electrode_positions=info.positions.clone(), coordinate_mask=info.coordinate_mask.clone(),
                      coordinate_system=info.coordinate_system, coordinate_unit=info.coordinate_unit,
                      event_id=trial.event_id if trial else None, label=trial.label if trial else None,
                      event_type=trial.event_type if trial else None,
                      boundary_source=trial.boundary_source if trial else 'continuous',
                      pretraining=self.pretraining)
        if self.include_audio:
            audio_window = ((start+self.audio_latency_s, end+self.audio_latency_s) if trial is None else
                            reader.event_window(trial.event_id,window_s=trial.window_s,latency_s=self.audio_latency_s))
            audio = (reader.get_audio(*audio_window) if trial is None else
                     reader.get_audio_by_event(trial.event_id,window_s=trial.window_s,latency_s=self.audio_latency_s))
            sample.update(audio=torch.as_tensor(audio.data.copy(), dtype=torch.float32),
                          audio_timestamps_s=torch.as_tensor(audio.timestamps_s.copy(), dtype=torch.float64),
                          audio_sampling_rate_hz=audio.sampling_rate_hz, audio_unit=audio.unit,
                          audio_window_s=audio_window)
            if self.log_mel_transform is not None:
                features = torch.as_tensor(self.log_mel_transform(audio.data, audio.sampling_rate_hz), dtype=torch.float32)
                if features.ndim != 2:
                    raise ValueError('log_mel_transform must return [mel_bins, frames]; handle stereo in the transform')
                sample['log_mel'] = features
        return sample

    def close(self):
        for recording in self._recordings.values():
            recording.close()
        self._recordings.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_recordings'], state['_pid'] = OrderedDict(), None
        return state

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if hasattr(self, '_recordings'):
            self.close()


def collate_ieeg(samples):
    """Pad independent channel/time axes. Padding has no physical timestamps."""
    if not samples:
        raise ValueError('Cannot collate an empty batch')
    for optional in ('audio','log_mel'):
        if any((optional in s) != (optional in samples[0]) for s in samples):
            raise ValueError(f'A batch must consistently enable or disable {optional}')
    batch = {key: [sample[key] for sample in samples] for key in samples[0]}
    size = len(samples)
    channels = [s['eeg'].shape[0] for s in samples]
    times = [s['eeg'].shape[1] for s in samples]
    batch['eeg'] = torch.zeros(size,max(channels),max(times),dtype=torch.float32)
    batch['eeg_timestamps_s'] = torch.full((size,max(times)),float('nan'),dtype=torch.float64)
    batch['eeg_time_mask'] = torch.zeros(size,max(times),dtype=torch.bool)
    batch['channel_mask'] = torch.zeros(size,max(channels),dtype=torch.bool)
    batch['electrode_positions'] = torch.zeros(size,max(channels),3,dtype=torch.float64)
    batch['coordinate_mask'] = torch.zeros(size,max(channels),dtype=torch.bool)
    for i,(sample,c,t) in enumerate(zip(samples,channels,times)):
        batch['eeg'][i,:c,:t] = sample['eeg']
        batch['eeg_timestamps_s'][i,:t] = sample['eeg_timestamps_s']
        batch['eeg_time_mask'][i,:t] = True
        batch['channel_mask'][i,:c] = True
        batch['electrode_positions'][i,:c] = sample['electrode_positions']
        batch['coordinate_mask'][i,:c] = sample['coordinate_mask']
    batch['channel_lengths'] = torch.tensor(channels)
    batch['eeg_lengths'] = torch.tensor(times)
    if 'audio' in samples[0]:
        counts = [1 if s['audio'].ndim == 1 else s['audio'].shape[0] for s in samples]
        lengths = [s['audio'].shape[-1] for s in samples]
        # Audio has a channel axis in a batch, including mono [B,1,T].
        batch['audio'] = torch.zeros(size,max(counts),max(lengths),dtype=torch.float32)
        batch['audio_timestamps_s'] = torch.full((size,max(lengths)),float('nan'),dtype=torch.float64)
        batch['audio_time_mask'] = torch.zeros(size,max(lengths),dtype=torch.bool)
        batch['audio_channel_mask'] = torch.zeros(size,max(counts),dtype=torch.bool)
        for i,(sample,c,t) in enumerate(zip(samples,counts,lengths)):
            batch['audio'][i,:c,:t] = sample['audio'].reshape(c,t)
            batch['audio_timestamps_s'][i,:t] = sample['audio_timestamps_s']
            batch['audio_time_mask'][i,:t] = True
            batch['audio_channel_mask'][i,:c] = True
        batch['audio_lengths'] = torch.tensor(lengths)
    if 'log_mel' in samples[0]:
        bins = samples[0]['log_mel'].shape[0]
        if any(s['log_mel'].shape[0] != bins for s in samples):
            raise ValueError('log_mel frequency dimensions differ')
        frames = [s['log_mel'].shape[-1] for s in samples]
        batch['log_mel'] = torch.zeros(size,bins,max(frames),dtype=torch.float32)
        batch['log_mel_time_mask'] = torch.zeros(size,max(frames),dtype=torch.bool)
        for i,(s,t) in enumerate(zip(samples,frames)):
            batch['log_mel'][i,:,:t] = s['log_mel']
            batch['log_mel_time_mask'][i,:t] = True
    for key in ('start_s','end_s','duration_s','eeg_sampling_rate_hz','audio_sampling_rate_hz'):
        if key in batch:
            batch[key] = torch.tensor(batch[key], dtype=torch.float64)
    for key in ('eeg_window_s','audio_window_s'):
        if key in batch:
            batch[key] = torch.tensor(batch[key], dtype=torch.float64)
    return batch


class _EpochSampler(Sampler):
    def __init__(self, dataset, shuffle, sampler=None):
        self.dataset, self.shuffle, self.sampler = dataset, shuffle, sampler
        self.epoch = 0

    def __len__(self):
        return len(self.sampler) if self.sampler is not None else len(self.dataset)

    def __iter__(self):
        # Snapshot epoch before iteration so prefetched batches keep their epoch.
        epoch = self.epoch
        if self.sampler is not None:
            if hasattr(self.sampler, 'set_epoch'):
                self.sampler.set_epoch(epoch)
            indices = iter(self.sampler)
        elif self.shuffle:
            seed = int(np.random.SeedSequence([self.dataset.seed,epoch]).generate_state(1,dtype=np.uint64)[0])
            generator = torch.Generator().manual_seed(seed)
            indices = torch.randperm(len(self.dataset),generator=generator).tolist()
        else:
            indices = range(len(self.dataset))
        return iter((epoch,int(i)) for i in indices)


class IEEGDataLoader(DataLoader):
    """Train shuffles trials once per epoch; evaluation keeps the index order.

    Each ``iter(loader)`` advances the epoch; ``set_epoch(n)`` explicitly resets
    it. Continuous windows depend only on dataset seed, epoch and index, so worker
    scheduling and persistent workers cannot reuse stale sampling state.
    Standard DataLoader kwargs (workers, pin_memory, drop_last, etc.) are passed
    through. Custom samplers are supported and may change once-per-trial behavior.
    """
    def __init__(self, dataset, batch_size=1, *, shuffle=None, sampler=None, collate_fn=collate_ieeg, **kwargs):
        if not isinstance(dataset, IEEGDataset):
            raise TypeError('IEEGDataLoader expects IEEGDataset')
        if kwargs.get('batch_sampler') is not None:
            raise ValueError('Use batch_size and sampler; custom batch_sampler is not supported')
        if sampler is not None and shuffle:
            raise ValueError('sampler and shuffle=True are mutually exclusive')
        if shuffle is None:
            shuffle = dataset.split == 'train' and dataset.pretrain_sampling == 'labeled' and sampler is None
        epoch_sampler = _EpochSampler(dataset,shuffle,sampler)
        self._next_epoch = dataset.epoch
        if 'generator' not in kwargs:
            kwargs['generator'] = torch.Generator().manual_seed(dataset.seed % (2**64))
        super().__init__(dataset,batch_size=batch_size,sampler=epoch_sampler,collate_fn=collate_fn,**kwargs)

    def set_epoch(self, epoch):
        self._next_epoch = _integer(epoch,'epoch')
        self.dataset.set_epoch(epoch)

    def __iter__(self):
        # No parent HDF5 handles should be inherited by fork workers.
        self.dataset.close()
        self.sampler.epoch = self._next_epoch
        self.dataset.set_epoch(self._next_epoch)
        self._next_epoch += 1
        return super().__iter__()
