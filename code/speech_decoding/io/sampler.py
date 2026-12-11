from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Optional, Union

import numpy as np
import torch
from torch.utils.data import Sampler

RandomGenerator = Union[np.random.Generator, torch.Generator]
LengthDistribution = Union[
    Sequence[float],
    np.ndarray,
    tuple[Sequence[float], Sequence[float]],
]


def _normalize_generator(generator: Optional[RandomGenerator]) -> RandomGenerator:
    if generator is None:
        return np.random.default_rng()
    if isinstance(generator, (np.random.Generator, torch.Generator)):
        return generator
    raise TypeError(f'Unsupported generator type: {type(generator).__name__}')


def _uniform(gen: RandomGenerator, low: float = 0.0, high: float = 1.0) -> float:
    if isinstance(gen, torch.Generator):
        u = float(torch.rand((1,), generator=gen, dtype=torch.float64).item())
        return u * (high - low) + low
    return float(gen.uniform(low, high))


def _normal(gen: RandomGenerator, loc: float = 0.0, scale: float = 1.0) -> float:
    if isinstance(gen, torch.Generator):
        return float(torch.normal(loc, scale, size=(1,),
                                  generator=gen, dtype=torch.float64).item())
    return float(gen.normal(loc, scale))


def _randint(gen: RandomGenerator, n: int) -> int:
    if isinstance(gen, torch.Generator):
        return int(torch.randint(0, n, (1,), generator=gen).item())
    return int(gen.integers(0, n))


def _permutation(gen: RandomGenerator, n: int) -> list[int]:
    if isinstance(gen, torch.Generator):
        return torch.randperm(n, generator=gen).tolist()
    return gen.permutation(n).tolist()


class UniformStartEmpiricalLengthSampler(Sampler):
    """Yield ``(start_s, end_s)`` windows with uniform start and empirical duration."""

    def __init__(
        self,
        interval: tuple[float, float],
        length_distribution: LengthDistribution,
        num_samples: Optional[int] = None,
        generator: Optional[RandomGenerator] = None,
        constrain_to_interval: bool = True,
        max_resamples: int = 5,
    ) -> None:
        self.interval = (float(interval[0]), float(interval[1]))
        if self.interval[0] >= self.interval[1]:
            raise ValueError('Interval start must be strictly less than interval end')
        self.num_samples = num_samples
        self.generator = _normalize_generator(generator)
        self.constrain_to_interval = constrain_to_interval
        self.max_resamples = max_resamples

        if isinstance(length_distribution, tuple) and len(length_distribution) == 2:
            vals, probs = length_distribution
            self.lengths = np.asarray(vals, dtype=float)
            self.probs = np.asarray(probs, dtype=float)
            if self.probs.shape != self.lengths.shape:
                raise ValueError('Length values and probabilities must have matching shapes')
            if not np.all(self.probs >= 0) or self.probs.sum() <= 0:
                raise ValueError('Probabilities must be non-negative and sum to > 0')
            self.probs /= self.probs.sum()
        else:
            self.lengths = np.asarray(length_distribution, dtype=float)
            self.probs = None

        if self.lengths.ndim != 1 or len(self.lengths) == 0:
            raise ValueError('Length distribution must be a non-empty 1D array-like')
        if not np.all(np.isfinite(self.lengths)) or not np.all(self.lengths > 0):
            raise ValueError('All lengths must be finite and positive')

    def _sample_length(self) -> float:
        if self.probs is not None:
            if isinstance(self.generator, torch.Generator):
                probs = torch.as_tensor(self.probs, dtype=torch.float64)
                idx = int(torch.multinomial(probs, 1, generator=self.generator).item())
            else:
                idx = int(self.generator.choice(len(self.lengths), p=self.probs))
            return float(self.lengths[idx])
        idx = _randint(self.generator, len(self.lengths))
        return float(self.lengths[idx])

    def __iter__(self) -> Iterator[tuple[float, float]]:
        count = 0
        min_start, max_end = self.interval
        width = max_end - min_start

        while self.num_samples is None or count < self.num_samples:
            length = self._sample_length()
            if self.constrain_to_interval:
                for _ in range(self.max_resamples):
                    if length <= width:
                        break
                    length = self._sample_length()
                if length > width:
                    length = width
                max_valid_start = max_end - length
                start = _uniform(self.generator, min_start, max_valid_start)
            else:
                start = _uniform(self.generator, min_start, max_end)

            yield (start, start + length)
            count += 1

    def __len__(self) -> int:
        if self.num_samples is None:
            raise TypeError('Infinite sampler has no length')
        return self.num_samples
