"""Stereo width, left/right balance and mono loss, overall and per band.

Every value comes from the average power of left, right, mid and side:
mid = (left + right) / 2 and side = (left - right) / 2. A full-scale sine reads
0 dB, as in waveform_statistics.
"""

import math
from dataclasses import dataclass

import numpy as np

from .audio import AudioError, Clip, load, to_db

EDGES = (20, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000)
MIN_FRAMES = 1024
BATCH = 64  # FFTs at a time
FLOOR = 1e-14  # -140 dB: below this is rounding, not sound
NOTHING = 1e-10  # a mid or side 100 dB under the other is rounding too


@dataclass
class Powers:
    left: float
    right: float
    cross: float  # average of left x right

    @property
    def level(self) -> float:
        return (self.left + self.right) / 2


def stereo(path: str, start: float = 0, end: float | None = None) -> dict:
    clip = load(path, start, end)
    channels = clip.data.shape[1]
    if channels == 1:
        raise AudioError("This file has only one channel, so it has no stereo width.")
    if channels > 2:
        raise AudioError("Only stereo files can be measured, and this has more channels.")
    overall, bands = band_powers(clip)
    return {
        "file": path,
        "sample_rate": clip.rate,
        "start": clip.start,
        "end": clip.end,
        "overall": describe(overall),
        "bands": [
            {"low_hz": low, "high_hz": high, **describe(p)} for low, high, p in bands
        ],
    }


def describe(p: Powers) -> dict:
    mid = max(0.0, (p.level + p.cross) / 2)
    side = max(0.0, (p.level - p.cross) / 2)
    if p.level < FLOOR:
        mid = side = 0.0
    if side < mid * NOTHING:
        side = 0.0
    if mid < side * NOTHING:
        mid = 0.0
    left, right = (x if x >= FLOOR else 0.0 for x in (p.left, p.right))
    both = left > 0 and right > 0
    return {
        "left_db": level_db(left),
        "right_db": level_db(right),
        "balance_db": ratio_db(left, right),
        "side_vs_mid_db": ratio_db(side, mid),
        "correlation": round(p.cross / math.sqrt(left * right), 3) if both else None,
        "mono_loss_db": ratio_db(p.level, mid),
    }


def level_db(power: float) -> float | None:
    db = to_db(power, power=True)
    return None if db is None else round(db, 2)


def ratio_db(a: float, b: float) -> float | None:
    return round(10 * math.log10(a / b), 2) if a > 0 and b > 0 else None


def band_powers(clip: Clip) -> tuple[Powers, list[tuple[int, int, Powers]]]:
    """Average powers of the whole range, and of each band. Mono counts as two
    equal channels."""
    if len(clip.data) < MIN_FRAMES:
        raise AudioError(
            f"The range is too short: this needs at least {MIN_FRAMES} samples."
        )
    size = 2 ** round(math.log2(clip.rate * 0.35))  # bins about 3 Hz apart
    left, right, cross = _spectra(clip.data[:, 0], clip.data[:, -1], size)
    hz = np.arange(size // 2 + 1) * clip.rate / size
    nyquist = clip.rate // 2

    def total(use) -> Powers:
        return Powers(*(float(x[use].sum()) for x in (left, right, cross)))

    bands = [
        (low, min(high, nyquist), total((hz >= low) & (hz < min(high, nyquist))))
        for low, high in zip(EDGES, EDGES[1:])
        if low < nyquist
    ]
    return total(slice(None)), bands


def _spectra(left: np.ndarray, right: np.ndarray, size: int):
    """Power of left, right and left x right in each bin.

    Hann windows a quarter apart, running past both ends, give every sample the
    same weight, so the bins add up to the signal's average power.
    """
    hop = size // 4
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
    starts = np.arange(hop - size, len(left), hop)
    totals = np.zeros((3, size // 2 + 1))
    for i in range(0, len(starts), BATCH):
        group = starts[i : i + BATCH]
        a, b = (_frames(x, group, size) * window for x in (left, right))
        a, b = np.fft.rfft(a, axis=1), np.fft.rfft(b, axis=1)
        totals[0] += (a.real**2 + a.imag**2).sum(axis=0)
        totals[1] += (b.real**2 + b.imag**2).sum(axis=0)
        totals[2] += (a.real * b.real + a.imag * b.imag).sum(axis=0)
    totals[:, 1:-1] *= 2  # the negative frequencies
    overlap = np.square(window).sum() / hop
    # The last 2 makes a full-scale sine 0 dB.
    return totals / (size * overlap * len(left)) * 2


def _frames(x: np.ndarray, starts: np.ndarray, size: int) -> np.ndarray:
    """Pieces of x, with silence where they run past its ends."""
    first, last = int(starts[0]), int(starts[-1]) + size
    piece = np.zeros(last - first)
    a, b = max(first, 0), min(last, len(x))
    piece[a - first : b - first] = x[a:b]
    step = int(starts[1] - starts[0]) if len(starts) > 1 else size
    return np.lib.stride_tricks.sliding_window_view(piece, size)[::step]
