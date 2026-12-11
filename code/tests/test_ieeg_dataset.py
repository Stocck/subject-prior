"""Two synthetic participants with heterogeneous montages and temporal splits."""
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from ieeg_dataset import IEEGDataset, IEEGDataLoader, collate_ieeg
from subject_recording import SubjectRecording


def make_subject(root, sid, *, channels, rate, audio_offset, events, task='words', stereo=False):
    folder = Path(root) / sid
    directory = folder / 'ieeg'
    directory.mkdir(parents=True, exist_ok=True)
    rid = f'{sid}_task-{task}'
    prefix = directory / rid
    Path(f'{prefix}_channels.tsv').write_text('name\ttype\tunits\tstatus\n' + ''.join(
        f'{n}\tSEEG\tµV\tgood\n' for n in channels))
    # Deliberately different row order, including a missing B coordinate.
    (directory/f'{sid}_space-ACPC_electrodes.tsv').write_text('name\tx\ty\tz\nA\t1\t2\t3\nB\t4\tn/a\t6\nC\t7\t8\t9\n')
    (directory/f'{sid}_space-ACPC_coordsystem.json').write_text(json.dumps({
        'iEEGCoordinateSystem': 'ACPC' if sid=='sub-01' else 'individual', 'iEEGCoordinateUnits':'mm'}))
    Path(f'{prefix}_ieeg.json').write_text(json.dumps({'SamplingFrequency':rate}))
    Path(f'{prefix}_events.tsv').write_text('onset\tduration\ttrial_type\tvalue\tsample\n' + ''.join(
        f'{a}\t{d}\t{kind}\t{word}\t{int(a*rate)}\n' for a,d,kind,word in events))
    with h5py.File(f'{prefix}_ieeg.nwb','w') as f:
        f['identifier']=sid
        for name, fs, offset, nch in [('iEEG',rate,0.,len(channels)),('Audio',rate*2,audio_offset,2 if stereo else 1)]:
            g=f.create_group(f'acquisition/{name}')
            count=int((10-offset)*fs)
            data=np.arange(count*nch).reshape(count,nch)
            if name=='Audio' and nch==1:
                data=data[:,0]
            d=g.create_dataset('data',data=data)
            d.attrs['unit']='µV' if name=='iEEG' else ''
            t=g.create_dataset('starting_time',data=100.+offset)
            t.attrs['rate']=fs
    return folder,rid


class MeanFrames:
    """Small deterministic feature callback, not an actual mel transform."""
    def __call__(self,audio,fs):
        return np.stack([audio[::2],audio[::2]*2])


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.one,self.rid1=make_subject(self.temp.name,'sub-01',channels=['B','A'],rate=10.,audio_offset=.25,
            events=[(1,.5,'word','same'),(2,1.,'word','same'),(4,2.,'word','other'),(6,1.,'fixation','+')])
        self.two,self.rid2=make_subject(self.temp.name,'sub-02',channels=['C','A','B'],rate=8.,audio_offset=.125,
            events=[(1,.75,'word','same'),(3,1.5,'word','next'),(7,1.,'fixation','+')])
        self.dirs=[self.one,self.two]

    def dataset(self, **kw):
        ds=IEEGDataset(self.dirs,**kw)
        self.addCleanup(ds.close)
        return ds

    def test_trial_epoch_once_and_train_eval_order(self):
        ds=self.dataset()
        self.assertEqual(len(ds),5)
        self.assertEqual(len(ds._recordings),0)
        self.assertEqual(len({(t.recording_id,t.event_id) for t in ds.index}),5)
        self.assertEqual(sum(t.label=='same' for t in ds.index),3)
        loader=IEEGDataLoader(ds,batch_size=2)
        orders=[]
        for epoch in range(2):
            batches=list(loader)
            indices=[i for batch in batches for i in batch['index']]
            self.assertEqual(sorted(indices),list(range(5)))
            self.assertTrue(all(e==epoch for b in batches for e in b['epoch']))
            orders.append(indices)
        loader2=IEEGDataLoader(self.dataset(),batch_size=2)
        self.assertEqual(orders[0],[i for b in loader2 for i in b['index']])
        validation=self.dataset(split='validation',recording_splits={self.rid1:'validation',self.rid2:'validation'})
        eval_loader=IEEGDataLoader(validation,batch_size=2)
        for _ in range(2):
            self.assertEqual([i for b in eval_loader for i in b['index']],list(range(5)))

    def test_labeled_pretraining_same_trials_and_shifted_reads(self):
        normal=self.dataset(include_audio=True,eeg_latency_s=-.1,audio_latency_s=.2)
        pretrain=self.dataset(include_audio=True,pretraining=True,eeg_latency_s=-.1,audio_latency_s=.2)
        self.assertEqual(normal.index,pretrain.index)
        for i in range(len(normal)):
            sample=normal[i]
            self.assertEqual(sample['event_type'],'word')
            torch.testing.assert_close(sample['eeg'],pretrain[i]['eeg'])
            torch.testing.assert_close(sample['audio'],pretrain[i]['audio'])
            self.assertAlmostEqual(sample['eeg_window_s'][0],sample['start_s']-.1)
            self.assertAlmostEqual(sample['audio_window_s'][0],sample['start_s']+.2)
            self.assertTrue(torch.all(sample['eeg_timestamps_s']>=sample['eeg_window_s'][0]))
            self.assertTrue(torch.all(sample['audio_timestamps_s']<sample['audio_window_s'][1]))

    def test_coordinates_overrides_masks_and_heterogeneous_batch(self):
        ds=self.dataset(include_audio=True,electrode_positions_by_subject={
            'sub-02':{'positions':{'A':(10,20,30),'C':(70,80,90)},'coordinate_system':'native2','unit':'cm'}})
        a,b=ds[0],ds[4]
        torch.testing.assert_close(a['electrode_positions'],torch.tensor([[0,0,0],[1,2,3]],dtype=torch.float64))
        self.assertEqual(b['channel_names'],('C','A','B'))
        self.assertEqual(b['electrode_positions'].tolist(),[[70,80,90],[10,20,30],[0,0,0]])
        self.assertEqual(b['coordinate_unit'],('cm',)*3)
        self.assertEqual(b['coordinate_system'],('native2',)*3)
        batch=collate_ieeg([a,b])
        self.assertEqual(batch['eeg'].shape,(2,3,12))
        self.assertEqual(batch['eeg_time_mask'].sum(1).tolist(),[5,12])
        self.assertEqual(batch['channel_mask'].sum(1).tolist(),[2,3])
        self.assertEqual(batch['coordinate_mask'].tolist(),[[False,True,False],[True,True,False]])
        self.assertEqual(batch['audio'].shape,(2,1,24))
        self.assertEqual(batch['audio_time_mask'].sum(1).tolist(),[10,24])
        self.assertTrue(torch.isnan(batch['eeg_timestamps_s'][0,5:]).all())
        self.assertTrue((batch['eeg'][0,2,:]==0).all())

    def manifest(self):
        return {rid:{'train':[(0,10)],'validation':[(5,7)],'test':[(8,9)]}
                for rid in (self.rid1,self.rid2)}

    def test_continuous_training_only_durations_and_latencies(self):
        ds=self.dataset(pretraining=True,pretrain_sampling='continuous',include_audio=True,
                        split_intervals=self.manifest(),eeg_latency_s=-.2,audio_latency_s=.3,
                        samples_per_epoch=120,seed=77)
        # The 4..6 trial crosses validation and must not enter the distribution.
        self.assertEqual(sorted(ds.duration_distribution_s),[.5,.75,1.,1.5])
        for i in range(len(ds)):
            s=ds[i]
            self.assertIsNone(s['event_id'])
            self.assertIsNone(s['label'])
            self.assertTrue(any(abs(s['duration_s']-d)<1e-12 for d in ds.duration_distribution_s))
            for key in ('eeg_window_s','audio_window_s'):
                a,b=s[key]
                self.assertGreaterEqual(a,0)
                self.assertLessEqual(b,10)
                self.assertFalse(a<7 and b>5)
                self.assertFalse(a<9 and b>8)
            self.assertGreaterEqual(s['audio_window_s'][0],ds.recordings[s['recording_id']].ranges['audio'][0])
        self.assertTrue(ds.excluded_trials)
        ds2=self.dataset(pretraining=True,pretrain_sampling='continuous')
        self.assertEqual(len(ds2),5)

    def test_duration_observations_are_per_trial_and_requested_window(self):
        ds=self.dataset(pretraining=True,pretrain_sampling='continuous',window_s=(-.25,.25))
        self.assertEqual(ds.duration_distribution_s,(.5,)*5)
        self.assertEqual(ds[0]['duration_s'],.5)

    def test_fixed_decimal_duration_is_one_point_distribution(self):
        ds=self.dataset(pretraining=True,pretrain_sampling='continuous',window_s=(.1,.3))
        self.assertEqual(len(set(ds.duration_distribution_s)),1)
        self.assertAlmostEqual(ds[0]['duration_s'],.2)
        exact=self.dataset(pretraining=True,pretrain_sampling='continuous',window_s=(.1,.3),
            split_intervals={rid:{'train':[(1.1,1.3)]} for rid in (self.rid1,self.rid2)})
        self.assertEqual(exact[0]['start_s'],1.1)
        self.assertEqual(exact[0]['end_s'],1.3)

    def test_exact_fit_blocks_and_latency_boundary_exclusion(self):
        ds=self.dataset(pretraining=True,pretrain_sampling='continuous',window_s=(0.,.5),
                        split_intervals={rid:{'train':[(1.,1.5)]} for rid in (self.rid1,self.rid2)})
        self.assertEqual(ds[0]['start_s'],1.)
        self.assertEqual(ds[0]['end_s'],1.5)
        shifted=self.dataset(eeg_latency_s=-.2,
                        split_intervals={rid:{'train':[(2.,5.)]} for rid in (self.rid1,self.rid2)})
        self.assertEqual(len(shifted),1)
        self.assertEqual(shifted[0]['subject_id'],'sub-02')

    def test_weighted_starts_follow_admissible_length(self):
        # For d=.5 the ranges of starts have lengths 1 and 3.
        ds=self.dataset(pretraining=True,pretrain_sampling='continuous',window_s=(0.,.5),
                        split_intervals={self.rid1:{'train':[(1,2.5)]},self.rid2:{'train':[(1,4.5)]}},
                        samples_per_epoch=1000,seed=5)
        choices,probs=ds._choices[.5]
        self.assertEqual([c[0] for c in choices],[self.rid1,self.rid2])
        np.testing.assert_allclose(probs,[.25,.75])
        self.assertEqual(len(ds.duration_distribution_s),4)
        samples=[ds[i] for i in range(len(ds))]
        first=[s for s in samples if s['recording_id']==self.rid1]
        self.assertAlmostEqual(len(first)/len(samples),.25,delta=.06)
        normalized=[(s['start_s']-1)/(1 if s['recording_id']==self.rid1 else 3) for s in samples]
        self.assertAlmostEqual(float(np.mean(normalized)),.5,delta=.05)

    def test_whole_record_split_and_no_train_leakage(self):
        ds=self.dataset(pretraining=True,pretrain_sampling='continuous',samples_per_epoch=8,
                        recording_splits={self.rid1:'train',self.rid2:'test'})
        self.assertEqual(ds.duration_distribution_s,(.5,1.,2.))
        self.assertTrue(all(ds[i]['subject_id']=='sub-01' for i in range(len(ds))))

    def test_seed_epoch_pickle_and_eeg_only_does_not_prepare_audio(self):
        # Even a broken Audio group does not affect EEG-only indexing or reads.
        for folder,rid in [(self.one,self.rid1),(self.two,self.rid2)]:
            with h5py.File(folder/'ieeg'/f'{rid}_ieeg.nwb','r+') as f:
                del f['acquisition/Audio/starting_time']
        with patch.object(SubjectRecording,'get_audio',side_effect=AssertionError('audio read')):
            ds=self.dataset(pretraining=True,pretrain_sampling='continuous',seed=42)
            self.assertNotIn('audio',ds[0])
            first=[ds[i]['start_s'] for i in range(5)]
            restored=pickle.loads(pickle.dumps(ds))
            self.addCleanup(restored.close)
            self.assertEqual(len(restored._recordings),0)
            self.assertEqual(first,[restored[i]['start_s'] for i in range(5)])
            ds.set_epoch(1)
            self.assertNotEqual(first,[ds[i]['start_s'] for i in range(5)])
            ds.set_epoch(0)
            self.assertEqual(first,[ds[i]['start_s'] for i in range(5)])

    def test_speech_boundaries_override_screen_window(self):
        eid=f'{self.rid1}:row-0'
        ds=self.dataset(speech_intervals_by_recording={self.rid1:{eid:(1.2,1.4)}})
        self.assertEqual(ds.index[0].boundary_source,'speech_annotation')
        self.assertAlmostEqual(ds[0]['start_s'],1.2)
        self.assertAlmostEqual(ds[0]['end_s'],1.4)
        ds=self.dataset(window_s=(-.1,.3),speech_intervals_by_recording={self.rid1:{eid:(1.2,1.4)}})
        self.assertAlmostEqual(ds[0]['start_s'],1.1)
        self.assertAlmostEqual(ds[0]['end_s'],1.5)

    def test_multiple_recordings_keep_ids(self):
        _,extra=make_subject(self.temp.name,'sub-01',channels=['B','A'],rate=10.,audio_offset=.25,
                            events=[(1,1,'word','extra')],task='extra')
        ds=self.dataset()
        self.assertEqual(len(ds),6)
        self.assertIn(extra,{ds[i]['recording_id'] for i in range(len(ds))})

    def test_invalid_configuration_missing_manifest_and_duration(self):
        for kw in [dict(pretrain_sampling='continuous'),dict(split='test',pretraining=True,pretrain_sampling='continuous'),
                   dict(pretrain_sampling='other'),dict(samples_per_epoch=4),dict(window_s=(1,1)),
                   dict(eeg_latency_s=float('nan')),dict(split_intervals={}),
                   dict(split_intervals={self.rid1:{'train':[(0,1)]}})]:
            with self.assertRaises(ValueError):
                self.dataset(**kw)
        path=self.one/'ieeg'/f'{self.rid1}_events.tsv'
        path.write_text('onset\tduration\ttrial_type\tvalue\n1\t0\tword\tno-duration\n')
        with self.assertRaisesRegex(ValueError,'window_s'):
            self.dataset()
        self.dataset(window_s=(0,.5))

    def test_overlapping_validation_test_and_empty_distribution(self):
        with self.assertRaisesRegex(ValueError,'overlap'):
            self.dataset(split_intervals={rid:{'validation':[(1,3)],'test':[(2,4)]} for rid in (self.rid1,self.rid2)})
        with self.assertRaisesRegex(ValueError,'No valid labeled train'):
            self.dataset(pretraining=True,pretrain_sampling='continuous',
                         split_intervals={rid:{'train':[(0,.2)]} for rid in (self.rid1,self.rid2)})

    def test_log_mel_callback_and_stereo_batch(self):
        ds=self.dataset(include_audio=True,log_mel_transform=MeanFrames())
        b=collate_ieeg([ds[0],ds[4]])
        self.assertEqual(b['log_mel'].shape,(2,2,12))
        self.assertEqual(b['log_mel_time_mask'].sum(1).tolist(),[5,12])
        ds.close()
        make_subject(self.temp.name,'sub-02',channels=['C','A','B'],rate=8.,audio_offset=.125,
                     events=[(1,.75,'word','same'),(3,1.5,'word','next')],stereo=True)
        stereo=self.dataset(include_audio=True)
        b=collate_ieeg([stereo[0],stereo[4]])
        self.assertEqual(b['audio'].shape,(2,2,24))
        self.assertEqual(b['audio_channel_mask'].sum(1).tolist(),[1,2])

    def test_cache_eviction_closes_readers(self):
        ds=self.dataset(max_open_recordings=1)
        ds[0]
        reader=next(iter(ds._recordings.values()))
        ds[4]
        self.assertTrue(reader._closed)
        self.assertEqual(len(ds._recordings),1)
        ds.close()
        self.assertEqual(len(ds._recordings),0)

    def test_workers_reproducibility_and_persistent_epoch(self):
        args=dict(pretraining=True,pretrain_sampling='continuous',seed=123,samples_per_epoch=8)
        direct=IEEGDataLoader(self.dataset(**args),batch_size=3,num_workers=0)
        worker_loader=IEEGDataLoader(self.dataset(**args),batch_size=3,num_workers=2,persistent_workers=True,timeout=30)
        # Include pickle-based workers explicitly, not just fork.
        spawned=IEEGDataLoader(self.dataset(**args),batch_size=3,num_workers=2,multiprocessing_context='spawn',timeout=30)
        try:
            for epoch in range(2):
                expected=list(direct)
                actual=list(worker_loader)
                for a,b in zip(expected,actual):
                    torch.testing.assert_close(a['eeg'],b['eeg'])
                    torch.testing.assert_close(a['start_s'],b['start_s'],rtol=0,atol=0)
                    self.assertEqual(a['epoch'],b['epoch'])
                if epoch==0:
                    for a,b in zip(expected,list(spawned)):
                        torch.testing.assert_close(a['start_s'],b['start_s'],rtol=0,atol=0)
            worker_loader.set_epoch(0)
            direct.set_epoch(0)
            for a,b in zip(list(worker_loader),list(direct)):
                torch.testing.assert_close(a['start_s'],b['start_s'],rtol=0,atol=0)
        finally:
            if worker_loader._iterator is not None:
                worker_loader._iterator._shutdown_workers()


if __name__=='__main__':
    unittest.main()
