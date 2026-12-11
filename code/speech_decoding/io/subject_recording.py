from __future__ import annotations

import configparser
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class SignalSlice:
    data: np.ndarray
    timestamps_s: np.ndarray
    sampling_rate_hz: float
    unit: str


@dataclass(frozen=True)
class Event:
    event_id: str
    onset_s: float
    duration_s: float | None
    label: str
    event_type: str | None
    sample: int | None
    source_row: int


@dataclass(frozen=True)
class Electrode:
    channel_name: str
    contacts: tuple[str, ...]
    x: float | None
    y: float | None
    z: float | None
    coordinate_system: str | None
    unit: str | None
    missing: bool
    status: str | None
    metadata: dict


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def _number(value):
    if value in (None, '', 'n/a'):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _one(paths, description, required=True):
    paths = sorted(paths)
    if len(paths) > 1:
        raise ValueError(f'Ambiguous {description}: {paths}')
    if not paths:
        if required:
            raise FileNotFoundError(f'Missing {description}')
        return None
    return paths[0]


class _Stream:
    def __init__(self, data, *, rate=None, start=0., timestamps=None,
                 conversion=1., offset=0., unit='', channel_conversion=1.,
                 clock_offset_s=0.):
        self.data = data
        self.timestamps = timestamps
        # Convert stream-local/absolute clock values into the recording's common
        # coordinate system. For BrainVision EEG this offset is zero; for an
        # Audio stream loaded from the matched NWB it is the paired NWB-iEEG
        # start time. Never infer this offset from the Audio stream alone.
        self.clock_offset_s = float(clock_offset_s)
        self.raw_start = float(timestamps[0]) if timestamps is not None else float(start)
        self.start = self.raw_start - self.clock_offset_s
        n = len(data)
        if not n:
            raise ValueError('Empty signal')
        self.timestamp_blocks = []
        self.backsteps = 0
        if timestamps is not None:
            if len(timestamps) != n:
                raise ValueError('Signal and timestamps lengths differ')
            previous = -np.inf
            for i in range(0, n, 16384):
                t = np.asarray(timestamps[i:i + 16384])
                if not np.all(np.isfinite(t)):
                    raise ValueError('Unsupported synchronization: nonfinite timestamps')
                self.backsteps += int(t[0] <= previous) + int(np.count_nonzero(np.diff(t) <= 0))
                self.timestamp_blocks.append((i, i + len(t), float(t.min()) - self.clock_offset_s, float(t.max()) - self.clock_offset_s))
                previous = t[-1]
            if rate is None:
                if n < 2:
                    raise ValueError('A single timestamp cannot determine sampling rate')
                rate = (n - 1) / (float(timestamps[-1]) - self.raw_start)
        if rate is None or not np.isfinite(rate) or rate <= 0:
            raise ValueError('Missing or invalid sampling rate')
        self.rate = float(rate)
        # Absolute acquisition timestamps can be around 1e7 seconds; subtracting
        # the clock origin then loses a few nanoseconds of float precision. Use
        # a sub-sample boundary tolerance so half-open reads do not gain/drop a
        # sample solely because of that cancellation error.
        clock_ulp = abs(float(np.spacing(self.raw_start)))
        self.time_precision_epsilon_s = min(0.25 / self.rate, max(1e-9, 4.0 * clock_ulp))
        self.lower = min(b[2] for b in self.timestamp_blocks) if timestamps is not None else self.start
        self.end = (max(b[3] for b in self.timestamp_blocks) + 1 / self.rate if timestamps is not None
                    else self.start + n / self.rate)
        self.conversion, self.offset = conversion, offset
        self.channel_conversion, self.unit = channel_conversion, unit

    def _time(self, index, origin):
        if self.timestamps is not None:
            return float(self.timestamps[index]) - self.clock_offset_s - origin
        return self.start - origin + index / self.rate

    def _index(self, value, origin):
        # Shift the comparison edge by the sub-sample precision tolerance.
        # This preserves [start, end) when timestamps carry a large epoch.
        threshold = value - self.time_precision_epsilon_s
        lo, hi = 0, len(self.data)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._time(mid, origin) < threshold:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def read(self, start, end, origin, eeg=False):
        if not np.isfinite([start, end]).all() or start >= end:
            raise ValueError('Expected finite start_s < end_s')

        # Defensive clamping for small floating-point misalignment or stream start/end jitter
        min_stream_t = self.lower - origin
        max_stream_t = self.end - origin
        
        # Clamp tiny epsilon boundary errors (e.g. within 1ms or a few microseconds)
        eps = 1e-3
        if min_stream_t - eps <= start < min_stream_t:
            start = min_stream_t
        if max_stream_t < end <= max_stream_t + eps:
            end = max_stream_t

        if start < min_stream_t or end > max_stream_t:
            raise ValueError(f'Window [{start}, {end}) outside stream '
                             f'[{min_stream_t}, {max_stream_t})')
        if self.backsteps:
            chunks, clocks = [], []
            for left, right, low, high in self.timestamp_blocks:
                if high - origin < start or low - origin >= end:
                    continue
                t = np.asarray(self.timestamps[left:right]) - self.clock_offset_s - origin
                mask = (t >= start - self.time_precision_epsilon_s) & (t < end - self.time_precision_epsilon_s)
                selected = np.flatnonzero(mask)
                if selected.size:
                    runs = np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1)
                    for run in runs:
                        chunks.append(np.asarray(self.data[left + run[0]:left + run[-1] + 1], dtype=float))
                    clocks.append(t[mask])
            values = np.concatenate(chunks) if chunks else np.empty((0,) + self.data.shape[1:])
            times = np.concatenate(clocks) if clocks else np.empty(0)
        else:
            left, right = self._index(start, origin), self._index(end, origin)
            values = np.asarray(self.data[left:right], dtype=float)
            times = (np.asarray(self.timestamps[left:right]) - self.clock_offset_s - origin if self.timestamps is not None
                     else self.start - origin + np.arange(left, right) / self.rate)
        values = values * self.conversion * self.channel_conversion + self.offset
        if eeg:
            values = values.T
        elif values.ndim == 2:
            values = values[:, 0] if values.shape[1] == 1 else values.T
        return SignalSlice(values, times, self.rate, self.unit)


def _nwb_stream(file, name, rate=None, *, clock_offset_s=0.):
    try:
        group = file[f'acquisition/{name}']
    except KeyError:
        raise ValueError(f'Missing NWB acquisition/{name}') from None
    data = group['data']
    if data.ndim not in (1, 2):
        raise ValueError(f'Unsupported {name} shape: {data.shape}')
    ts = group.get('timestamps')
    start = group.get('starting_time')
    if ts is None and start is None:
        raise ValueError(f'Unsupported synchronization: {name} has no time base')
    stored_rate = start.attrs.get('rate') if start is not None else None
    return _Stream(data, rate=stored_rate if stored_rate is not None else rate,
                   start=float(start[()]) if start is not None else 0., timestamps=ts,
                   conversion=data.attrs.get('conversion', 1.),
                   offset=data.attrs.get('offset', 0.),
                   channel_conversion=group['channel_conversion'][:] if 'channel_conversion' in group else 1.,
                   unit=_text(data.attrs.get('unit', '')),
                   clock_offset_s=clock_offset_s)


class SubjectRecording:
    """Use ``from_folder`` and a context manager to close NWB and memmap handles."""

    @classmethod
    def from_folder(cls, folder, *, recording=None, audio_nwb_path=None, audio_sampling_rate_hz=48000., load_audio=True):
        self = cls()
        self._files, self._maps, self._closed = [], [], False
        try:
            self._load(Path(folder), recording, audio_nwb_path, audio_sampling_rate_hz, load_audio)
        except BaseException:
            self.close()
            raise
        return self

    def _open(self, path):
        f = h5py.File(path, 'r')
        self._files.append(f)
        return f

    def _load(self, folder, recording, audio_nwb_path, audio_sampling_rate_hz, load_audio):
        directory = folder / 'ieeg' if (folder / 'ieeg').is_dir() else folder
        sources = list(directory.glob('*_ieeg.nwb')) + list(directory.glob('*_ieeg.vhdr'))
        if recording is not None:
            sources = [p for p in sources if p.name.rsplit('_ieeg.', 1)[0] == recording]
        source = _one(sources, 'recording; pass recording=<BIDS basename>')
        self.recording_id = source.name.rsplit('_ieeg.', 1)[0]
        self.source_path = source
        prefix = directory / self.recording_id
        self.channels = _rows(Path(f'{prefix}_channels.tsv'))
        names = tuple(r['name'] for r in self.channels)
        if len(set(names)) != len(names):
            raise ValueError('Duplicate channel names')
        meta_path = Path(f'{prefix}_ieeg.json')
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        rate = meta.get('SamplingFrequency')
        nwb = None
        if source.suffix == '.nwb':
            nwb = self._open(source)
            self._eeg = _nwb_stream(nwb, 'iEEG', rate)
            self.channel_names = names
        else:
            self._eeg, self.channel_names = self._brainvision(source)
            if set(names) != set(self.channel_names):
                raise ValueError('BrainVision and channels.tsv channel names differ')
        if self._eeg.data.ndim != 2 or self._eeg.data.shape[1] != len(names):
            raise ValueError('iEEG shape does not match channels.tsv')
        self.audio_nwb_path = source if nwb is not None else None
        paired_nwb_eeg = None
        if audio_nwb_path is None and nwb is None:
            root = directory.parent.parent
            candidate = (root / 'sourcedata/osf-nrgx6/SingleWordProductionDutch-iBIDS'
                         / directory.parent.name / 'ieeg' / f'{self.recording_id}_ieeg.nwb')
            if candidate.exists():
                audio_nwb_path = candidate
        if audio_nwb_path is not None and Path(audio_nwb_path).resolve() != source.resolve():
            other = self._open(audio_nwb_path)
            paired_nwb_eeg = self._verify_pair(other)
            nwb = other
            self.audio_nwb_path = Path(audio_nwb_path)

        # If the user-facing EEG file is BrainVision, its sample clock starts
        # at 0 s. The matching NWB file contains the same EEG samples (verified
        # above) and provides the acquisition clock origin shared with Audio.
        # Rebase only the NWB Audio clock by that paired-NWB EEG origin. This
        # preserves any genuine lead/lag between the first EEG and Audio samples.
        audio_clock_offset_s = 0.0
        if load_audio and nwb is not None and source.suffix.lower() == '.vhdr':
            if paired_nwb_eeg is None:
                raise ValueError(
                    'Cannot align NWB Audio to BrainVision iEEG: the matching NWB '
                    'iEEG timebase was not available/verified. Supply audio_nwb_path '
                    'to the matching NWB recording; refusing to guess the clock offset.'
                )
            audio_clock_offset_s = paired_nwb_eeg.start

        self._paired_nwb_eeg = paired_nwb_eeg
        self._paired_nwb_eeg_clock_origin_s = (paired_nwb_eeg.start if paired_nwb_eeg is not None else None)
        self._audio_clock_offset_s = audio_clock_offset_s
        self._audio = (_nwb_stream(nwb, 'Audio', audio_sampling_rate_hz,
                                  clock_offset_s=audio_clock_offset_s)
                       if load_audio and nwb is not None and 'Audio' in nwb['acquisition'] else None)
        self._origin = self._eeg.start
        self.events = self._load_events(Path(f'{prefix}_events.tsv')) if Path(f'{prefix}_events.tsv').exists() else ()
        self._event_map = {e.event_id: e for e in self.events}
        self.electrodes = self._load_electrodes(directory)
        self.sample_onset_checks = self._check_events()

    def _brainvision(self, path):
        config = configparser.ConfigParser(interpolation=None)
        content = path.read_text(encoding='utf-8-sig')
        config.read_string(content[content.index('[Common Infos]'):])
        common = config['Common Infos']
        if common['DataFormat'] != 'BINARY' or common['DataOrientation'] != 'MULTIPLEXED':
            raise ValueError('Only multiplexed binary BrainVision is supported')
        dtype = {'INT_16': '<i2', 'INT_32': '<i4', 'IEEE_FLOAT_32': '<f4'}.get(config['Binary Infos']['BinaryFormat'])
        if dtype is None:
            raise ValueError('Unsupported BrainVision binary format')
        count = int(common['NumberOfChannels'])
        infos = [config['Channel Infos'][f'Ch{i+1}'].split(',') for i in range(count)]
        names = tuple(row[0].replace('\\1', ',') for row in infos)
        units = {row[3] for row in infos}
        if len(units) != 1:
            raise ValueError('Mixed BrainVision units are unsupported')
        raw_path = path.parent / common['DataFile']
        frame_size = np.dtype(dtype).itemsize * count
        if raw_path.stat().st_size % frame_size:
            raise ValueError('Truncated BrainVision binary data')
        data = np.memmap(raw_path, dtype=dtype, mode='r', shape=(raw_path.stat().st_size // frame_size, count))
        self._maps.append(data)
        return _Stream(data, rate=1e6 / float(common['SamplingInterval']),
                       channel_conversion=np.array([float(row[2] or 1) for row in infos]),
                       unit=units.pop()), names

    def _verify_pair(self, other):
        candidate = _nwb_stream(other, 'iEEG', self._eeg.rate)
        subject = self.recording_id.split('_')[0]
        if _text(other['identifier'][()]) != subject:
            raise ValueError('Audio NWB participant identifier does not match')
        expected = f'{self.recording_id}_ieeg.nwb'
        if Path(other.filename).name != expected:
            raise ValueError('Audio NWB recording basename does not match')
        if candidate.data.shape != self._eeg.data.shape or not np.isclose(candidate.rate, self._eeg.rate, rtol=1e-5):
            raise ValueError('Unsupported synchronization: iEEG shape/rate mismatch')
        other_channels = Path(other.filename).with_name(f'{self.recording_id}_channels.tsv')
        if not other_channels.exists() or tuple(r['name'] for r in _rows(other_channels)) != self.channel_names:
            raise ValueError('Cannot verify audio NWB channel order')
        for left in range(0, len(candidate.data), 16384):
            right = left + 16384
            a = (np.asarray(self._eeg.data[left:right], dtype=float) * self._eeg.conversion
                 * self._eeg.channel_conversion + self._eeg.offset)
            b = (np.asarray(candidate.data[left:right], dtype=float) * candidate.conversion
                 * candidate.channel_conversion + candidate.offset)
            if self._eeg.unit != candidate.unit or not np.allclose(a, b, rtol=1e-10, atol=1e-10):
                raise ValueError('Unsupported synchronization: source iEEG values/units differ')
        if self._eeg.timestamps is not None:
            if candidate.timestamps is None:
                raise ValueError('Unsupported synchronization: source has no explicit iEEG timestamps')
            if self._eeg.start != candidate.start:
                raise ValueError('Unsupported synchronization: iEEG clock origins differ')
        return candidate

    def _load_events(self, path):
        if not path.exists():
            return ()
        rows = _rows(path)
        events = []
        for i, row in enumerate(rows):
            event_id = row.get('event_id') or f'evt_{i}'
            onset_s = _number(row.get('onset'))
            if onset_s is None:
                continue
            duration_s = _number(row.get('duration'))
            label = row.get('label') or row.get('trial_type') or ''
            event_type = row.get('event_type') or row.get('type')
            sample = int(_number(row.get('sample'))) if row.get('sample') is not None else None
            events.append(Event(event_id, onset_s, duration_s, label, event_type, sample, i))
        return tuple(events)

    def _load_electrodes(self, directory):
        prefix = directory / self.recording_id
        path = Path(f'{prefix}_electrodes.tsv')
        if not path.exists():
            path = directory / f'{self.recording_id.split("_")[0]}_electrodes.tsv'
        if not path.exists():
            return ()
        rows = _rows(path)
        electrodes = []
        for row in rows:
            name = row['name']
            contacts = tuple(c.strip() for c in row.get('contacts', '').split(',') if c.strip())
            x, y, z = _number(row.get('x')), _number(row.get('y')), _number(row.get('z'))
            coord_sys = row.get('coord_system') or row.get('space')
            unit = row.get('unit')
            missing = row.get('group', '').lower() == 'bad' or (x is None and y is None and z is None)
            status = row.get('status')
            electrodes.append(Electrode(name, contacts, x, y, z, coord_sys, unit, missing, status, row))
        return tuple(electrodes)

    def _check_events(self):
        checks = []
        for event in self.events:
            if event.sample is None:
                continue
            valid = 0 <= event.sample < len(self._eeg.data)
            measured = self._eeg._time(event.sample, self._origin) if valid else None
            error = measured - event.onset_s if valid else None
            checks.append(dict(event_id=event.event_id, sample=event.sample,
                               onset_s=event.onset_s, sample_time_s=measured,
                               error_s=error, consistent=valid and abs(error) <= 1 / self._eeg.rate,
                               nominal_error_s=event.sample / self._eeg.rate - event.onset_s))
        return tuple(checks)

    def _read(self, stream, start_s, end_s, eeg=False):
        if self._closed:
            raise RuntimeError('Recording is closed')
        if stream is None:
            raise ValueError('Audio unavailable; supply audio_nwb_path to matching original NWB')
        return stream.read(start_s, end_s, self._origin, eeg)

    def get_eeg(self, start_s, end_s):
        return self._read(self._eeg, start_s, end_s, True)

    def get_audio(self, start_s, end_s):
        return self._read(self._audio, start_s, end_s)

    def _event_window(self, event_id, latency_s, window_s):
        try:
            event = self._event_map[event_id]
        except KeyError:
            raise KeyError(f'Unknown event_id: {event_id!r}') from None
        if window_s is None:
            if event.duration_s is None or event.duration_s <= 0:
                raise ValueError('Event has no positive duration; supply window_s=(left, right)')
            window_s = (0., event.duration_s)
        if len(window_s) != 2 or not np.isfinite(window_s).all() or window_s[0] >= window_s[1]:
            raise ValueError('Expected finite window_s=(left, right), left < right')
        return tuple(event.onset_s + latency_s + value for value in window_s)

    def event_window(self, event_id, *, latency_s=0., window_s=None):
        return self._event_window(event_id, latency_s, window_s)

    def get_eeg_by_event(self, event_id, *, latency_s=0., window_s=None):
        return self.get_eeg(*self._event_window(event_id, latency_s, window_s))

    def get_audio_by_event(self, event_id, *, latency_s=0., window_s=None):
        return self.get_audio(*self._event_window(event_id, latency_s, window_s))

    @property
    def time_ranges_s(self):
        return {name: (stream.lower - self._origin, stream.end - self._origin)
                for name, stream in [('eeg', self._eeg), ('audio', self._audio)] if stream is not None}

    def close(self):
        if not self._closed:
            for f in self._files:
                try:
                    f.close()
                except Exception:
                    pass
            for data in self._maps:
                try:
                    data._mmap.close()
                except Exception:
                    pass
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError('Recording is closed')
        return self

    def __exit__(self, *exc):
        self.close()
