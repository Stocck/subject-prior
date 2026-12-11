"""Dataset + collate поверх SubjectRecording и сэмплеров окон."""
from __future__ import annotations

from itertools import islice
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def materialize(sampler: Iterable, n: int | None = None) -> list[tuple[float, float]]:
    """``list(sampler)`` или первые ``n`` окон бесконечного сэмплера."""
    if n is None:
        return list(sampler)
    return list(islice(sampler, n))


class WindowDataset(Dataset):
    """Окна ``(start_s, end_s)`` → тензоры сигналов + попавшие в окно события."""

    def __init__(
        self,
        rec,
        windows: Sequence[tuple[float, float]],
        *,
        stream: str = 'eeg',
        with_events: bool = True,
    ) -> None:
        if stream not in ('eeg', 'audio', 'both'):
            raise ValueError("stream must be 'eeg', 'audio' or 'both'")
        self._rec = rec if callable(rec) else rec
        self._is_factory = callable(rec) and not hasattr(rec, 'get_eeg')
        self.windows = list(windows)
        if not self.windows:
            raise ValueError('windows must be non-empty')
        self.stream = stream
        self.with_events = with_events

        if with_events:
            r = self._get_rec()
            onsets = np.asarray([e.onset_s for e in r.events], dtype=float)
            self._order = np.argsort(onsets, kind='stable')
            self._sorted_onsets = onsets[self._order]
        else:
            self._order = None
            self._sorted_onsets = None

    def _get_rec(self):
        if self._is_factory:
            if self._rec is None:
                self._rec = self._rec.__call__() if callable(self._rec) else self._rec
            return self._rec
        return self._rec

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict:
        start_s, end_s = self.windows[i]
        rec = self._get_rec()
        res = {'start_s': start_s, 'end_s': end_s}

        if self.stream in ('eeg', 'both'):
            slice_eeg = rec.get_eeg(start_s, end_s)
            res['eeg'] = torch.from_numpy(slice_eeg.data).float()
            res['eeg_times_s'] = torch.from_numpy(slice_eeg.timestamps_s).float()

        if self.stream in ('audio', 'both'):
            slice_audio = rec.get_audio(start_s, end_s)
            res['audio'] = torch.from_numpy(slice_audio.data).float()

        if self.with_events and self._sorted_onsets is not None:
            left = np.searchsorted(self._sorted_onsets, start_s, side='left')
            right = np.searchsorted(self._sorted_onsets, end_s, side='right')
            matched_indices = self._order[left:right]
            res['event_indices'] = torch.from_numpy(matched_indices).long()
            res['event_labels'] = [rec.events[idx].label for idx in matched_indices]

        return res

    def close(self):
        if not self._is_factory and hasattr(self._rec, 'close'):
            self._rec.close()
