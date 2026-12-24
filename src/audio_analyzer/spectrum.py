"""Average spectrum and its strongest peaks. A full-scale sine reads 0 dB."""

import math

import numpy as np
from scipy import signal

from .audio import AudioError, load, to_db

SIZES = [2**n for n in range(10, 17)]
BATCH = 64  # FFTs at a time
HANN_NOISE_BANDWIDTH = 1.5  # bins; a tone's bins add up to this times its power
FLOOR = 1e-14  # -140 dB: below this is rounding, not sound
MIN_DIP_DB = 3  # a peak must rise this far out of its surroundings
PEAK_RANGE = 1e-8  # ignore peaks 80 dB below the strongest
SAME_NOTE = 0.9  # semitones: closer peaks count as one moving note
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def spectrum(
    path: str,
    start: float = 0,
    end: float | None = None,
    fft_size: int = 16384,
    peaks: int = 10,
) -> dict:
    if fft_size not in SIZES:
        raise AudioError("fft_size must be a power of two from 1024 to 65536.")
    if not 1 <= peaks <= 100:
        raise AudioError("peaks must be from 1 to 100.")
    clip = load(path, start, end)
    if len(clip.data) < SIZES[0]:
        raise AudioError(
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
    batches = [frames[i : i + BATCH] for i in range(0, len(frames), BATCH)]
    count = len(frames)
    if (len(x) - size) % (size // 2):  # one more window to cover the end
        batches.append(x[np.newaxis, -size:])
        count += 1
    total = np.zeros(size // 2 + 1)
    for batch in batches:
        bins = np.fft.rfft(batch * window, axis=1)
        total += np.square(np.abs(bins)).sum(axis=0)
    power = total / count * (2 / window.sum()) ** 2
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
    """Strongest first, with one entry for a note whose pitch moves a little."""
    tops, _ = signal.find_peaks(
        10 * np.log10(np.maximum(power, FLOOR)), prominence=MIN_DIP_DB
    )
    levels = np.convolve(power, np.ones(7), "same")[tops] / HANN_NOISE_BANDWIDTH
    order = np.argsort(-levels)
    tops, levels = tops[order], levels[order]
    if len(tops):
        audible = levels > levels[0] * PEAK_RANGE
        tops, levels = tops[audible], levels[audible]
    result = []
    while len(tops) and len(result) < limit:
        i, level = int(tops[0]), float(levels[0])
        hz = _interpolate(power, i) * spacing
        result.append(
            {"hz": round(hz, 2), "db": to_db(level, power=True), "note": _note(hz)}
        )
        apart = np.abs(12 * np.log2(tops / i)) > SAME_NOTE
        real = power[tops] > 2 * level * _leakage(np.abs(tops - i))
        tops, levels = tops[apart & real], levels[apart & real]
    return result


def _leakage(bins: np.ndarray) -> np.ndarray:
    """Highest power a tone's Hann side lobes can reach this many bins away."""
    d = np.maximum(bins, 2) - 0.5  # the tone may sit half a bin closer
    return np.where(bins <= 2, 1.0, (1 / (math.pi * d * (d * d - 1))) ** 2)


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
