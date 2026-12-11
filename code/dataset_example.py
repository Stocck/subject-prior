"""Run one real batch of supervised, labeled-pretrain and continuous-pretrain data.

From code/: python dataset_example.py --output dataset_validation.json
Use --num-workers 2 to exercise process-local lazy reading on the same recordings.
"""
import argparse
import json
from pathlib import Path

from ieeg_dataset import IEEGDataset, IEEGDataLoader
from subject_recording import SubjectRecording


def run_examples(root, subjects=('sub-01','sub-06'), num_workers=0):
    subject_dirs = [Path(root)/sid for sid in subjects]
    split_intervals = {}
    for folder in subject_dirs:
        directory = folder/'ieeg'
        paths = sorted([*directory.glob('*_ieeg.nwb'),*directory.glob('*_ieeg.vhdr')])
        if not paths:
            raise FileNotFoundError(f'No recordings found in {directory}')
        for path in paths:
            rid = path.name.rsplit('_ieeg.',1)[0]
            with SubjectRecording.from_folder(folder,recording=rid,load_audio=False) as subject:
                left,right = subject.time_ranges_s['eeg']
            # Contiguous blocks are fractions of this recording, not random trials.
            cut1,cut2 = left+.6*(right-left),left+.8*(right-left)
            split_intervals[rid] = {'train':[(left,cut1)],'validation':[(cut1,cut2)],'test':[(cut2,right)]}
    result = dict(dataset='NEMAR nm000371 v1.0.2',split_intervals=split_intervals,num_workers=num_workers,modes={})
    for name,options in [
        ('supervised',dict(include_audio=True)),
        ('pretrain_labeled',dict(pretraining=True,pretrain_sampling='labeled',include_audio=False)),
        ('pretrain_continuous',dict(pretraining=True,pretrain_sampling='continuous',samples_per_epoch=16,include_audio=True)),
    ]:
        with IEEGDataset(subject_dirs,split='train',split_intervals=split_intervals,
                         eeg_latency_s=-.1,audio_latency_s=0.,seed=42,**options) as dataset:
            loader = IEEGDataLoader(dataset,batch_size=4,num_workers=num_workers)
            batch = next(iter(loader))
            record = dict(dataset_length=len(dataset),labeled_train_trials=len(dataset.train_index),
                          excluded_trials=len(dataset.excluded_trials),
                          empirical_duration_range_s=[min(dataset.duration_distribution_s),max(dataset.duration_distribution_s)],
                          subject_id=batch['subject_id'],recording_id=batch['recording_id'],
                          event_id=batch['event_id'],label=batch['label'],
                          eeg_shape=list(batch['eeg'].shape),eeg_lengths=batch['eeg_lengths'].tolist(),
                          eeg_sampling_rate_hz=batch['eeg_sampling_rate_hz'].tolist(),
                          windows_s=list(zip(batch['start_s'].tolist(),batch['end_s'].tolist())),
                          eeg_windows_s=batch['eeg_window_s'].tolist(),
                          channel_lengths=batch['channel_lengths'].tolist(),
                          coordinate_counts=batch['coordinate_mask'].sum(1).tolist(),
                          has_audio='audio' in batch)
            if 'audio' in batch:
                record.update(audio_shape=list(batch['audio'].shape),audio_lengths=batch['audio_lengths'].tolist(),
                              audio_windows_s=batch['audio_window_s'].tolist(),
                              audio_sampling_rate_hz=batch['audio_sampling_rate_hz'].tolist())
            result['modes'][name] = record
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).parent/'data.nemar.org/nm000371/v1.0.2')
    parser.add_argument('--subjects',nargs='+',default=['sub-01','sub-06'])
    parser.add_argument('--num-workers',type=int,default=0)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=run_examples(args.root,args.subjects,args.num_workers)
    text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        args.output.write_text(text+'\n')
    print(text)


if __name__=='__main__':
    main()
