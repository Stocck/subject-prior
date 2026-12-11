"""Tiny synthetic HDF5/BrainVision fixtures, no dataset download needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from subject_recording import SubjectRecording, _Stream


RECORDING = 'sub-01_task-wordProduction'


def fixture(root, *, explicit=False, stereo=False, backsteps=False):
    folder = Path(root) / 'sub-01'
    ieeg = folder / 'ieeg'
    ieeg.mkdir(parents=True, exist_ok=True)
    prefix = ieeg / RECORDING
    Path(f'{prefix}_channels.tsv').write_text('name\ttype\tunits\tstatus\nB\tSEEG\tV\tbad\nA\tSEEG\tV\tgood\n')
    (ieeg / 'sub-01_space-ACPC_electrodes.tsv').write_text('name\tx\ty\tz\nA\t1\t2\t3\nB\t4\tn/a\t6\n')
    (ieeg / 'sub-01_space-ACPC_coordsystem.json').write_text(json.dumps({'iEEGCoordinateSystem': 'ACPC', 'iEEGCoordinateUnits': 'mm'}))
    Path(f'{prefix}_ieeg.json').write_text(json.dumps({'SamplingFrequency': 10.}))
    Path(f'{prefix}_events.tsv').write_text('onset\tduration\ttrial_type\tvalue\tsample\n1\t0.5\tword\twoord\t10\n2\t0.5\tword\twoord\t20\n3\tn/a\tword\tgeen\t30\n3.5\t0\tword\tnul\t35\n')
    with h5py.File(f'{prefix}_ieeg.nwb', 'w') as f:
        f['identifier'] = 'sub-01'
        for name, rate, start, data in [
            ('iEEG', 10., 100., np.arange(80).reshape(40, 2)),
            ('Audio', 20., 100.25, np.arange(75 * (2 if stereo else 1)).reshape(75, 2) if stereo else np.arange(75)),
        ]:
            g = f.create_group(f'acquisition/{name}')
            d = g.create_dataset('data', data=data)
            d.attrs['unit'] = 'V' if name == 'iEEG' else 'arbitrary'
            d.attrs['conversion'] = 2.
            d.attrs['offset'] = 3.
            if explicit:
                t = start + np.arange(len(data)) / rate
                if backsteps:
                    t[12] = t[11] - .01
                g['timestamps'] = t
            else:
                t = g.create_dataset('starting_time', data=start)
                t.attrs['rate'] = rate
    return folder


class SubjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = fixture(self.temp.name)

    def load(self, **kw):
        s = SubjectRecording.from_folder(self.folder, **kw)
        self.addCleanup(s.close)
        return s

    def test_scaling_order_units_rates_and_offset(self):
        s = self.load()
        eeg = s.get_eeg(1., 1.5)
        assert_array_equal(eeg.data, (np.arange(80).reshape(40, 2)[10:15] * 2 + 3).T)
        assert_allclose(eeg.timestamps_s, np.arange(10, 15) / 10)
        self.assertEqual((eeg.unit, eeg.sampling_rate_hz), ('V', 10.))
        audio = s.get_audio(.25, .75)
        assert_array_equal(audio.data, np.arange(10) * 2 + 3)
        assert_allclose(audio.timestamps_s, .25 + np.arange(10) / 20)
        self.assertEqual(audio.sampling_rate_hz, 20.)
        self.assertEqual(s.channel_names, ('B', 'A'))
        self.assertEqual(s.electrodes[1].x, 1.)
        self.assertEqual(s.electrodes[0].status, 'bad')
        self.assertTrue(s.electrodes[0].missing)
        self.assertEqual(s.electrodes[1].unit, 'mm')

    def test_half_open_adjacent_windows_and_exact_edges(self):
        s = self.load()
        for getter in (s.get_eeg, s.get_audio):
            a, b, whole = getter(.3, 1.1), getter(1.1, 2.), getter(.3, 2.)
            assert_array_equal(np.concatenate([a.timestamps_s, b.timestamps_s]), whole.timestamps_s)
            assert_array_equal(np.concatenate([a.data, b.data], axis=-1), whole.data)
            self.assertTrue(np.all(a.timestamps_s < 1.1))
            self.assertTrue(np.all(b.timestamps_s >= 1.1))

    def test_event_ids_repetitions_latency_and_windows(self):
        s = self.load()
        a, b = s.events[:2]
        self.assertEqual(a.label, b.label)
        self.assertNotEqual(a.event_id, b.event_id)
        self.assertEqual(a.event_id, f'{RECORDING}:row-0')
        for getter, by_event in [(s.get_eeg, s.get_eeg_by_event), (s.get_audio, s.get_audio_by_event)]:
            for delay in (-.1, .2):
                assert_array_equal(by_event(a.event_id, latency_s=delay).data,
                                   getter(1. + delay, 1.5 + delay).data)
            assert_array_equal(by_event(a.event_id, window_s=(-.2, .3)).data, getter(.8, 1.3).data)
            for e in s.events[2:]:
                with self.assertRaisesRegex(ValueError, 'window_s'):
                    by_event(e.event_id)
                by_event(e.event_id, window_s=(0., .1))
            with self.assertRaisesRegex(KeyError, 'Unknown event_id'):
                by_event('missing')

    def test_bad_windows_and_closed_file(self):
        s = self.load()
        for start, end in [(2, 1), (1, 1), (-.1, 1), (0, 5), (float('nan'), 1)]:
            with self.assertRaises(ValueError):
                s.get_eeg(start, end)
        with self.assertRaisesRegex(ValueError, 'outside stream'):
            s.get_audio(0, 1)
        handles = list(s._files)
        s.close()
        self.assertTrue(all(not f.id.valid for f in handles))
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            s.get_eeg(1, 2)

    def test_stream_independence(self):
        s = self.load()
        with patch.object(s._audio, 'read', side_effect=AssertionError('audio read')):
            s.get_eeg(1, 2)
            s.get_eeg_by_event(s.events[0].event_id)
        with patch.object(s._eeg, 'read', side_effect=AssertionError('eeg read')):
            s.get_audio(1, 2)
            s.get_audio_by_event(s.events[0].event_id)

    def test_explicit_timestamps_with_backsteps_and_stereo(self):
        fixture(self.temp.name, explicit=True, stereo=True, backsteps=True)
        s = self.load(audio_sampling_rate_hz=20.)
        for getter, stream in [(s.get_eeg, s._eeg), (s.get_audio, s._audio)]:
            x = getter(.5, 1.2)
            times = stream.timestamps[:] - s._origin
            mask = (times >= .5) & (times < 1.2)
            assert_array_equal(x.timestamps_s, times[mask])
            assert_array_equal(x.data, (stream.data[:][mask] * 2 + 3).T)
            a,b = getter(.5,1.1), getter(1.1,1.2)
            self.assertEqual(len(a.timestamps_s) + len(b.timestamps_s), len(x.timestamps_s))
        self.assertEqual(s.get_audio(.5, 1.2).data.ndim, 2)

    def test_monotonic_explicit_times_do_not_use_nominal_boundaries(self):
        fixture(self.temp.name, explicit=True)
        path = self.folder / 'ieeg' / f'{RECORDING}_ieeg.nwb'
        with h5py.File(path, 'r+') as f:
            f['acquisition/iEEG/timestamps'][:] = 100 + np.arange(40) / 10 + np.arange(40) * .004
        s = self.load(audio_sampling_rate_hz=20.)
        x = s.get_eeg(1., 1.5)
        self.assertAlmostEqual(x.timestamps_s[0], 1.04)
        self.assertFalse(s.sample_onset_checks[-1]['consistent'])

    def test_ambiguity_and_explicit_selection(self):
        path = self.folder / 'ieeg' / 'sub-01_task-other_ieeg.vhdr'
        path.touch()
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            self.load()
        self.load(recording=RECORDING)

    def test_native_ids_and_invalid_sample(self):
        path = self.folder / 'ieeg' / f'{RECORDING}_events.tsv'
        path.write_text('event_id\tonset\tduration\tvalue\tsample\na\t1\t.5\tx\t10\nb\t2\t.5\tx\t20\n')
        self.assertEqual(self.load().events[0].event_id, 'a')
        path.write_text('onset\tduration\tsample\n1\t1\t1.5\n')
        with self.assertRaisesRegex(ValueError, 'sample'):
            self.load()

    def make_bv(self):
        original = self.folder / 'ieeg' / f'{RECORDING}_ieeg.nwb'
        src = Path(self.temp.name) / 'original'
        src.mkdir()
        moved = src / original.name
        original.rename(moved)
        moved.with_name(f'{RECORDING}_channels.tsv').write_text((self.folder / 'ieeg' / f'{RECORDING}_channels.tsv').read_text())
        with h5py.File(moved, 'r+') as f:
            g=f['acquisition/iEEG']
            g['data'].attrs['conversion']=1.
            g['data'].attrs['offset']=0.
        prefix = self.folder / 'ieeg' / RECORDING
        Path(f'{prefix}_ieeg.eeg').write_bytes(np.arange(80, dtype='<i2').tobytes())
        Path(f'{prefix}_ieeg.vhdr').write_text(f'Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nDataFile={RECORDING}_ieeg.eeg\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=2\nSamplingInterval=100000\n[Binary Infos]\nBinaryFormat=INT_16\n[Channel Infos]\nCh1=B,,1,V\nCh2=A,,1,V\n')
        return moved

    def test_brainvision_pair_and_memory_map_close(self):
        moved = self.make_bv()
        s=self.load(audio_nwb_path=moved)
        assert_array_equal(s.get_eeg(1,1.5).data, np.arange(80).reshape(40,2)[10:15].T)
        self.assertEqual(s.get_audio(.25,.5).data.shape,(5,))
        data=s._maps[0]
        s.close()
        self.assertTrue(data._mmap.closed)

    def test_mismatched_source_and_missing_audio(self):
        moved=self.make_bv()
        s=self.load()
        with self.assertRaisesRegex(ValueError,'audio_nwb_path'):
            s.get_audio(1,2)
        with h5py.File(moved,'r+') as f:
            f['acquisition/iEEG/data'][10,0] = 999
        with self.assertRaisesRegex(ValueError,'values/units differ'):
            self.load(audio_nwb_path=moved)
        with h5py.File(moved,'r+') as f:
            del f['identifier']
            f['identifier']='sub-02'
        with self.assertRaisesRegex(ValueError,'participant'):
            self.load(audio_nwb_path=moved)

    def test_bipolar_has_no_invented_coordinates(self):
        channels=self.folder/'ieeg'/f'{RECORDING}_channels.tsv'
        channels.write_text(channels.read_text().replace('B\t','B-A\t'))
        s=self.load()
        self.assertEqual(s.electrodes[0].contacts,('B','A'))
        self.assertIsNone(s.electrodes[0].x)
        self.assertTrue(s.electrodes[0].missing)

    def test_slice_only_reads_requested_regular_fragment(self):
        class Spy:
            shape=(100,2)
            def __len__(self): return 100
            def __getitem__(self,key):
                self.key=key
                return np.zeros((key.stop-key.start,2))
        spy=Spy()
        stream=_Stream(spy,rate=10.)
        stream.read(1.,2.,0.,True)
        self.assertEqual(spy.key,slice(10,20))


if __name__ == '__main__':
    unittest.main()
