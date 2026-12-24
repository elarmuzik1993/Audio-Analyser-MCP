"""Average spectrum and its strongest peaks. A full-scale sine reads 0 dB."""

import math

import numpy as np
from scipy import signal

from .audio import RxError, load, to_db

SIZES = [2**n for n in range(10, 17)]
BATCH = 64  # FFTs at a time
HANN_NOISE_BANDWIDTH = 1.5  # bins; a tone's bins add up to this times its power
FLOOR = 1e-14  # -140 dB: below this is rounding, not sound
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def spectrum(
    path: str,
    start: float = 0,
    end: float | None = None,
    fft_size: int = 16384,
    peaks: int = 10,
) -> dict:
    if fft_size not in SIZES:
        raise RxError("fft_size must be a power of two from 1024 to 65536.")
    clip = load(path, start, end)
    if len(clip.data) < SIZES[0]:
        raise RxError(
            f"The range is too short: a spectrum needs at least {SIZES[0]} samples."
        )
    size = max(n for n in SIZES if n <= min(fft_size, len(clip.data)))
    channels = []
    for c in range(clip.data.shape[1]):
        power = _average_power(clip.data[:, c], size)
        channels.append(
            {
                "bands": _bands(power, clip.rate / size),
                "peaks": _peaks(power, clip.rate / size, peaks),
            }
        )
    return {
        "file": path,
        "sample_rate": clip.rate,
        "start": clip.start,
        "end": clip.end,
        "fft_size": size,
        "channels": channels,
    }


def _average_power(x: np.ndarray, size: int) -> np.ndarray:
    window = signal.get_window("hann", size)
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[:: size // 2]
    total = np.zeros(size // 2 + 1)
    for i in range(0, len(frames), BATCH):
        bins = np.fft.rfft(frames[i : i + BATCH] * window, axis=1)
        total += np.square(np.abs(bins)).sum(axis=0)
    power = total / len(frames) * (2 / window.sum()) ** 2
    power[power < FLOOR] = 0.0
    return power


def _bands(power: np.ndarray, spacing: float) -> list[dict]:
    """Highest level in each 1/3-octave band from 20 Hz up."""
    nyquist = (len(power) - 1) * spacing
    bands = []
    k = -17
    while (centre := 1000 * 2 ** (k / 3)) <= nyquist:
        low = math.ceil(centre * 2 ** (-1 / 6) / spacing)
        high = math.floor(centre * 2 ** (1 / 6) / spacing)
        if high < low:  # narrower than one bin
            low = high = round(centre / spacing)
        bands.append(
            {
                "hz": round(centre, 1),
                "db": to_db(float(power[low : high + 1].max()), power=True),
            }
        )
        k += 1
    return bands


def _peaks(power: np.ndarray, spacing: float, limit: int) -> list[dict]:
    middle = power[1:-1]
    tops = 1 + np.flatnonzero((middle > power[:-2]) & (middle >= power[2:]))
    accepted: list[tuple[int, float]] = []
    for i in tops[np.argsort(-power[tops])]:
        if len(accepted) >= limit:
            break
        if any(power[i] <= 2 * p * _leakage(abs(i - j)) for j, p in accepted):
            continue
        level = float(power[max(0, i - 3) : i + 4].sum()) / HANN_NOISE_BANDWIDTH
        accepted.append((int(i), level))
    accepted.sort(key=lambda peak: -peak[1])
    result = []
    for i, level in accepted:
        hz = _interpolate(power, i) * spacing
        result.append(
            {"hz": round(hz, 2), "db": to_db(level, power=True), "note": _note(hz)}
        )
    return result


def _leakage(bins: int) -> float:
    """Highest power a tone's Hann side lobes can reach this many bins away."""
    if bins <= 2:
        return 1.0
    d = bins - 0.5  # the tone may sit half a bin closer
    return (1 / (math.pi * d * (d * d - 1))) ** 2


def _interpolate(power: np.ndarray, i: int) -> float:
    """Peak position in bins, exact for a steady tone under a Hann window."""
    left, top, right = np.sqrt(power[i - 1 : i + 2])
    side = 1 if right >= left else -1
    ratio = max(left, right) / top
    return i + side * max(0.0, float((2 * ratio - 1) / (ratio + 1)))


def _note(hz: float) -> str | None:
    midi = 69 + 12 * math.log2(hz / 440)
    nearest = round(midi)
    if nearest < 0:
        return None
    cents = round((midi - nearest) * 100)
    name = f"{NOTES[nearest % 12]}{nearest // 12 - 1}"
    return f"{name} {cents:+d}c" if cents else name
