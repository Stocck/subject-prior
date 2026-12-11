from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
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

# ---------------------------------------------------------------------------
# Small helpers that hide the NumPy vs torch.Generator API differences.
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Sampler 1: uniform start, empirical length.
# ---------------------------------------------------------------------------
class UniformStartEmpiricalLengthSampler(Sampler):

    """Yield ``(start_s, end_s)`` windows with a uniform start and an
    empirically distributed duration.

    * The **start** time is drawn uniformly from the allowed range.
    * The **length** is drawn from an empirical distribution of observed
      lengths (with replacement), either uniformly over samples or according
      to provided probabilities.
    * When ``constrain_to_interval=True`` (default), the length is redrawn up
      to ``max_resamples`` times until it fits the interval width; only if
      every attempt fails is it finally clipped to ``width``. This preserves
      the empirical shape whenever possible and degrades gracefully when the
      distribution has mass beyond the interval.

    Parameters
    ----------
    interval : (float, float)
        Global ``(min, max)`` range for the *start* time. When
        ``constrain_to_interval=True`` the start is additionally limited so
        that ``[start, start + length]`` stays inside ``interval``.
    length_distribution
        Either

        - a 1-D array-like of observed lengths → sampled uniformly, or
        - a ``(values, probabilities)`` pair → sampled with those weights.

        Required; must be non-empty, all lengths > 0 and finite.
    num_samples : int | None
        Number of windows produced per iteration. ``None`` makes the sampler
        infinite (``__len__`` then raises ``TypeError``).
    generator : torch.Generator | np.random.Generator | None
        Random source used for both the start and the length draws.
        Defaults to ``np.random.default_rng()``.
    constrain_to_interval : bool
        If ``True`` (default) both bounds of every produced window lie inside
        ``interval``. If ``False`` only the start is constrained; the end may
        exceed ``interval[1]``, and no retry/clip logic runs.
    max_resamples : int
        Number of extra length draws attempted after the initial one, before
        falling back to clipping. Default ``5``.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> sampler = UniformStartEmpiricalLengthSampler(
    ...     interval=(0.0, 600.0),
    ...     length_distribution=[0.5, 0.75, 1.0],
    ...     num_samples=128, generator=rng,
    ... )
    >>> next(iter(sampler))
    (…start…, …end…)
    """

    def __init__(
        self,
        interval: tuple[float, float],
        length_distribution: LengthDistribution,
        num_samples: Optional[int] = None,
        *,
        generator: Optional[RandomGenerator] = None,
        constrain_to_interval: bool = True,
        max_resamples: int = 5,
    ) -> None:
        if len(interval) != 2:
            raise ValueError(f'interval must be (min, max), got {interval!r}')
        lo, hi = float(interval[0]), float(interval[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ValueError(
                f'interval must satisfy finite min < max, got {interval!r}'
            )
        self.interval = (lo, hi)
        self.width = hi - lo
        self.constrain_to_interval = bool(constrain_to_interval)

        values, probs = self._normalize_distribution(length_distribution)
        if np.any(values <= 0):
            raise ValueError(
                'Length distribution must contain only positive lengths'
            )
        self._values = values.astype(float, copy=False)
        self._probs = probs
        self._cum = None if probs is None else np.cumsum(probs)

        if num_samples is not None:
            num_samples = int(num_samples)
            if num_samples < 0:
                raise ValueError('num_samples must be non-negative')
        self.num_samples = num_samples

        max_resamples = int(max_resamples)
        if max_resamples < 0:
            raise ValueError('max_resamples must be non-negative')
        self.max_resamples = max_resamples

        self.generator = _normalize_generator(generator)

        # Diagnostics: how many windows ended up clipped to the interval width.
        self.num_clipped = 0

    # ------------------------------------------------------------------ #
    # Distribution handling
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_distribution(distribution: LengthDistribution):
        if isinstance(distribution, tuple) and len(distribution) == 2:
            values = np.asarray(distribution[0], dtype=float).ravel()
            probs = np.asarray(distribution[1], dtype=float).ravel()
            if values.shape != probs.shape:
                raise ValueError('length_distribution values/probs shape mismatch')
            if values.size == 0:
                raise ValueError('length_distribution must be non-empty')
            if not (np.all(np.isfinite(values)) and np.all(np.isfinite(probs))):
                raise ValueError('length_distribution must contain finite values')
            if np.any(probs < 0):
                raise ValueError('length_distribution probabilities must be >= 0')
            total = float(probs.sum())
            if total <= 0:
                raise ValueError(
                    'length_distribution probabilities must sum to > 0'
                )
            return values, probs / total

        values = np.asarray(distribution, dtype=float).ravel()
        if values.size == 0:
            raise ValueError('length_distribution must be non-empty')
        if not np.all(np.isfinite(values)):
            raise ValueError('length_distribution must contain finite values')
        return values, None

    def _draw_length(self) -> float:
        if self._probs is None:
            return float(self._values[_randint(self.generator, len(self._values))])
        u = _uniform(self.generator)
        idx = int(np.searchsorted(self._cum, u, side='right'))
        idx = min(idx, len(self._values) - 1)
        return float(self._values[idx])

    # ------------------------------------------------------------------ #
    # Sampling
    # ------------------------------------------------------------------ #
    def _next(self) -> tuple[float, float]:
        lo, hi = self.interval

        if not self.constrain_to_interval:
            length = self._draw_length()
            start = _uniform(self.generator, lo, hi)
            return (float(start), float(start + length))

        # Initial draw + up to ``max_resamples`` re-draws to find a length
        # that fits the interval. Only if every attempt fails, clip.
        length = self._draw_length()
        attempt = 0
        while length > self.width and attempt < self.max_resamples:
            length = self._draw_length()
            attempt += 1
        if length > self.width:
            length = self.width
            self.num_clipped += 1

        max_start = hi - length
        start = lo if max_start <= lo else _uniform(self.generator, lo, max_start)
        return (float(start), float(start + length))

    def __iter__(self) -> Iterator[tuple[float, float]]:
        if self.num_samples is None:
            while True:
                yield self._next()
        else:
            for _ in range(self.num_samples):
                yield self._next()

    def __len__(self) -> int:
        if self.num_samples is None:
            raise TypeError(
                'num_samples=None; this sampler is infinite and has no length'
            )
        return self.num_samples


DeviationSampler = Callable[[RandomGenerator], float]


# ---------------------------------------------------------------------------
# Convenience factories for ``deviation_sampler``. They close over nothing;
# the RNG is supplied by the sampler at call time, so a single seed controls
# shuffle and deviation jointly.
# ---------------------------------------------------------------------------
def normal_deviation(scale: float, loc: float = 0.0) -> DeviationSampler:
    """Deviation sampler drawing ``N(loc, scale)``. ``scale == 0`` → constant ``loc``."""
    if not np.isfinite(scale) or scale < 0:
        raise ValueError('scale must be finite and non-negative')
    if not np.isfinite(loc):
        raise ValueError('loc must be finite')

    def _sampler(rng: RandomGenerator) -> float:
        return _normal(rng, loc, scale)

    return _sampler


def uniform_deviation(half_width: float, loc: float = 0.0) -> DeviationSampler:
    """Deviation sampler drawing ``U(loc - half_width, loc + half_width)``."""
    if not np.isfinite(half_width) or half_width < 0:
        raise ValueError('half_width must be finite and non-negative')
    if not np.isfinite(loc):
        raise ValueError('loc must be finite')

    def _sampler(rng: RandomGenerator) -> float:
        return _uniform(rng, loc - half_width, loc + half_width)

    return _sampler


class ShuffledOffsetIntervalsSampler(Sampler):
    """Walk a fixed list of intervals in shuffled order, perturbing each
    interval by a deterministic offset plus a random deviation.

    For every interval ``(a, b)``::

        d_start = deviation_sampler(generator)   # 0.0 if sampler is None
        d_end   = deviation_sampler(generator)   # second, independent draw
        yield (a + offset + d_start, b + offset + d_end)

    The deviation sampler is invoked **twice per interval** — once for the
    start bound, once for the end bound — exactly as required. When
    ``deviation_sampler`` is ``None`` the deviation is the degenerate
    distribution at ``0`` and no RNG call is consumed.

    Parameters
    ----------
    intervals : Sequence[(float, float)]
        Source intervals, each finite with ``start < end``.
    offset : float
        Deterministic shift applied to both bounds.
    deviation_sampler : Callable[[RandomGenerator], float] | None
        Callable receiving the class-level RNG and returning a scalar
        deviation. Called twice per interval. ``None`` (default) means the
        degenerate distribution at ``0`` — i.e. no perturbation at all.
        Use :func:`normal_deviation` / :func:`uniform_deviation` for the
        standard shapes, or pass any custom callable for full freedom.
    generator : torch.Generator | np.random.Generator | None
        Single RNG shared by the shuffle and every ``deviation_sampler`` call,
        so one seed controls all randomness.
    shuffle : bool
        Shuffle index order on every epoch (default ``True``).
    ensure_positive_duration : bool
        If ``True`` (default), swap bounds when the perturbed interval came
        out inverted, so ``start < end`` always holds.

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> base = [(0.5, 1.5), (2.0, 3.0), (5.0, 6.25)]
    >>> sampler = ShuffledOffsetIntervalsSampler(
    ...     base, offset=0.05,
    ...     deviation_sampler=normal_deviation(0.02),
    ...     generator=rng,
    ... )
    >>> len(sampler)
    3

    >>> # No perturbation at all — just a deterministic offset:
    >>> flat = ShuffledOffsetIntervalsSampler(base, offset=0.05)
    """

    def __init__(
        self,
        intervals: Sequence[tuple[float, float]],
        offset: float = 0.0,
        deviation_sampler: Optional[DeviationSampler] = None,
        *,
        generator: Optional[RandomGenerator] = None,
        shuffle: bool = True,
        ensure_positive_duration: bool = True,
    ) -> None:
        intervals = tuple(intervals)
        if not intervals:
            raise ValueError('intervals must be non-empty')
        cleaned = []
        for i, item in enumerate(intervals):
            if len(item) != 2:
                raise ValueError(
                    f'intervals[{i}] must be (start, end), got {item!r}'
                )
            a, b = float(item[0]), float(item[1])
            if not (np.isfinite(a) and np.isfinite(b)) or a >= b:
                raise ValueError(
                    f'intervals[{i}] must satisfy finite start < end, got {item!r}'
                )
            cleaned.append((a, b))
        self.intervals = tuple(cleaned)

        self.offset = float(offset)
        if not np.isfinite(self.offset):
            raise ValueError('offset must be finite')

        if deviation_sampler is not None and not callable(deviation_sampler):
            raise TypeError(
                'deviation_sampler must be a callable ``(rng) -> float`` '
                'or None (degenerate at 0), '
                f'got {type(deviation_sampler).__name__}'
            )
        self._deviation_sampler = deviation_sampler

        self.generator = _normalize_generator(generator)
        self.shuffle = bool(shuffle)
        self.ensure_positive_duration = bool(ensure_positive_duration)

    # ------------------------------------------------------------------ #
    # Deviation
    # ------------------------------------------------------------------ #
    def _draw_deviation(self) -> float:
        if self._deviation_sampler is None:
            return 0.0
        value = self._deviation_sampler(self.generator)
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(
                f'deviation_sampler returned non-finite value: {value!r}'
            )
        return value

    # ------------------------------------------------------------------ #
    # Iteration
    # ------------------------------------------------------------------ #
    def __iter__(self) -> Iterator[tuple[float, float]]:
        n = len(self.intervals)
        order = _permutation(self.generator, n) if self.shuffle else list(range(n))
        for idx in order:
            a, b = self.intervals[idx]
            d_start = self._draw_deviation()
            d_end = self._draw_deviation()  # second independent draw
            start = a + self.offset + d_start
            end = b + self.offset + d_end
            if self.ensure_positive_duration and start >= end:
                start, end = end, start
            yield (float(start), float(end))

    def __len__(self) -> int:
        return len(self.intervals)