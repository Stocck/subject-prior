"""Dataset + collate поверх SubjectRecording и сэмплеров окон.

Sampler'ы выдают поток (start_s, end_s). Чтобы DataLoader мог их
батчить, есть два пути:

* **Map-style** — материализовать окна и использовать ``WindowDataset``
  (рекомендуется, работает с любым ``num_workers``).
* **Iter** — ``IterableWindowDataset`` для бесконечных сэмплеров
  (только ``num_workers=0``).
"""
from __future__ import annotations

from itertools import islice
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset


# ---------------------------------------------------------------------------
# Утилита: превратить сэмплер в список окон
# ---------------------------------------------------------------------------
def materialize(sampler: Iterable, n: int | None = None) -> list[tuple[float, float]]:
    """``list(sampler)`` или первые ``n`` окон бесконечного сэмплера."""
    if n is None:
        return list(sampler)
    return list(islice(sampler, n))


# ---------------------------------------------------------------------------
# Map-style Dataset
# ---------------------------------------------------------------------------
class WindowDataset(Dataset):
    """Окна ``(start_s, end_s)`` → тензоры сигналов + попавшие в окно события.

    Parameters
    ----------
    rec : SubjectRecording | Callable[[], SubjectRecording]
        Открытая запись (для ``num_workers=0``) **или** фабрика
        ``lambda: SubjectRecording.from_folder(...)``. Фабрика нужна
        для ``num_workers>0``: h5py/memmap не переживают fork, поэтому
        каждая воркер-копия должна открывать запись сама. Кэш — в
        ``self._rec``; закройте датасет вручную через ``.close()``.
    windows : Sequence[(float, float)]
        Материализованные окна, например ``materialize(sampler, 4096)``.
    stream : {'eeg', 'audio', 'both'}
        Какие сигналы читать.
    with_events : bool
        Добавлять индексы и метки событий, чьи ``onset_s`` попали в окно.

    ``__getitem__(i)`` возвращает ``dict``:

    ====================  ======================================
    ``start_s``, ``end_s``  float
    ``eeg``                 torch.FloatTensor [C_eeg, T]      (если stream in {'eeg','both'})
    ``eeg_times_s``         torch.FloatTensor [T]
    ``audio``               torch.FloatTensor [T] или [C_a, T] (если stream in {'audio','both'})
    ``event_indices``       torch.LongTensor [K]              (если with_events)
    ``event_labels``        list[str] длины K
    ====================  ======================================
    """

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

    # -- запись: либо уже открыта, либо открываем по требованию ----------
    def _get_rec(self):
        if self._is_factory:
            if self._rec is None:
                self._rec = self._rec.__call__() if callable(self._rec) else self._rec
            return self._rec
        return self._rec

    def __len__(self) -> int:
        return len(self.windows)

    def _events_in(self, start: float, end: float) -> list[int]:
        if self._order is None:
            return []
        lo = int(np.searchsorted(self._sorted_onsets, start, side='left'))
        hi = int(np.searchsorted(self._sorted_onsets, end, side='left'))
        return [int(self._order[i]) for i in range(lo, hi)]

    def __getitem__(self, i: int) -> dict:
        rec = self._get_rec()
        start, end = self.windows[i]
        item: dict = {'start_s': float(start), 'end_s': float(end)}

        if self.stream in ('eeg', 'both'):
            sl = rec.get_eeg(start, end)
            item['eeg'] = torch.from_numpy(
                np.ascontiguousarray(sl.data, dtype=np.float32)
            )
            item['eeg_times_s'] = torch.from_numpy(
                sl.timestamps_s.astype(np.float32, copy=False)
            )

        if self.stream in ('audio', 'both'):
            sl = rec.get_audio(start, end)
            item['audio'] = torch.from_numpy(
                np.ascontiguousarray(sl.data, dtype=np.float32)
            )

        if self.with_events:
            idxs = self._events_in(start, end)
            item['event_indices'] = torch.tensor(idxs, dtype=torch.long)
            item['event_labels'] = [rec.events[j].label for j in idxs]

        return item

    def close(self) -> None:
        """Закрыть запись, если она была открыта фабрикой."""
        if self._is_factory and self._rec is not None:
            self._rec.close()
            self._rec = None


# ---------------------------------------------------------------------------
# Iterable-вариант для бесконечных сэмплеров (num_workers=0)
# ---------------------------------------------------------------------------
class IterableWindowDataset(IterableDataset):
    """Поток окон из сэмплера без материализации. Поддерживает
    бесконечные сэмплеры, но **только** ``num_workers=0`` — иначе
    каждый воркер получит свою копию и данные будут дублироваться.
    """

    def __init__(self, rec, sampler: Iterable, *, stream: str = 'eeg') -> None:
        self.rec = rec
        self.sampler = sampler
        self.stream = stream
        # предвычисляем события так же, как в WindowDataset
        onsets = np.asarray([e.onset_s for e in rec.events], dtype=float)
        self._order = np.argsort(onsets, kind='stable')
        self._sorted_onsets = onsets[self._order]

    def _events_in(self, start: float, end: float) -> list[int]:
        lo = int(np.searchsorted(self._sorted_onsets, start, side='left'))
        hi = int(np.searchsorted(self._sorted_onsets, end, side='left'))
        return [int(self._order[i]) for i in range(lo, hi)]

    def __iter__(self):
        for start, end in self.sampler:
            item: dict = {'start_s': float(start), 'end_s': float(end)}
            if self.stream in ('eeg', 'both'):
                sl = self.rec.get_eeg(start, end)
                item['eeg'] = torch.from_numpy(
                    np.ascontiguousarray(sl.data, dtype=np.float32)
                )
            if self.stream in ('audio', 'both'):
                sl = self.rec.get_audio(start, end)
                item['audio'] = torch.from_numpy(
                    np.ascontiguousarray(sl.data, dtype=np.float32)
                )
            idxs = self._events_in(start, end)
            item['event_indices'] = torch.tensor(idxs, dtype=torch.long)
            item['event_labels'] = [self.rec.events[j].label for j in idxs]
            yield item


# ---------------------------------------------------------------------------
# collate_fn: паддинг переменной длины по оси времени
# ---------------------------------------------------------------------------
def collate_windows(batch: list[dict]) -> dict:
    """Склеивает список ``__getitem__``-ов в батч.

    Сигналы паддятся нулями справа до ``max T`` в батче; реальные длины
    кладутся в ``<key>_lengths``. События не паддятся — остаются
    списками (у окон разное число событий).
    """
    out: dict = {
        'start_s': torch.tensor([b['start_s'] for b in batch]),
        'end_s': torch.tensor([b['end_s'] for b in batch]),
    }
    for key in ('eeg', 'audio'):
        if key not in batch[0]:
            continue
        tensors = [b[key] for b in batch]
        lengths = torch.tensor([t.shape[-1] for t in tensors], dtype=torch.long)
        max_len = int(lengths.max())

        if tensors[0].dim() == 1:                       # [T]
            padded = torch.zeros(len(tensors), max_len)
            for i, t in enumerate(tensors):
                padded[i, :t.shape[0]] = t
        else:                                            # [C, T]
            C = tensors[0].shape[0]
            padded = torch.zeros(len(tensors), C, max_len)
            for i, t in enumerate(tensors):
                padded[i, :, :t.shape[1]] = t

        out[key] = padded
        out[f'{key}_lengths'] = lengths

    if 'eeg_times_s' in batch[0]:
        out['eeg_times_s'] = [b['eeg_times_s'] for b in batch]
    if 'event_indices' in batch[0]:
        out['event_indices'] = [b['event_indices'] for b in batch]
        out['event_labels'] = [b['event_labels'] for b in batch]

    return out