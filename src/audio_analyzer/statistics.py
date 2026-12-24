"""The values in RX's Waveform Statistics window.

Definitions follow the RX 12 manual (pages 233-234), ITU-R BS.1770 and
EBU Tech 3342. RX departs from them for momentary and short-term loudness, whose
windows fade in and out; those shapes and steps were measured from RX 12 with
test tones and songs. Audio is processed in blocks so long files fit in memory.
"""

import math

import numpy as np
from scipy import signal

from .audio import CONTEXT, Clip, AudioError, load, to_db

BLOCK = 1 << 20  # frames per block
SINE_CREST_DB = 20 * math.log10(math.sqrt(2))  # AES-17: full-scale sine = 0 dB


def waveform_statistics(
    path: str, start: float = 0, end: float | None = None, rms_reference: str = "aes17"
) -> dict:
    if rms_reference not in ("aes17", "square"):
        raise AudioError("rms_reference must be aes17 or square.")
    clip = load(path, start, end)
    offset = SINE_CREST_DB if rms_reference == "aes17" else 0.0
    return {
        "file": path,
        "sample_rate": clip.rate,
        "start": clip.start,
        "end": clip.end,
        "duration": clip.end - clip.start,
        "rms_reference": rms_reference,
        "channels": [
            _channel(clip, c, offset) for c in range(clip.data.shape[1])
        ],
        "loudness": _loudness(clip),
    }


def _channel(clip: Clip, c: int, rms_offset: float) -> dict:
    x, rate = clip.data[:, c], clip.rate
    sample_peak = max(float(x.max()), -float(x.min()))
    true_peak, clipped = _true_peak(clip.padded[:, c], clip.lead, len(x), rate)
    total = sum(float(np.sum(np.square(b))) for b in _blocks(x)) / len(x)
    mean = sum(float(np.sum(b)) for b in _blocks(x)) / len(x)
    low, high = _rms_range(x, rate)

    def rms(power):
        level = to_db(power, power=True) if power is not None else None
        return None if level is None else level + rms_offset

    return {
        "true_peak_db": to_db(max(true_peak, sample_peak)),
        "sample_peak_db": to_db(sample_peak),
        "max_rms_db": rms(high),
        "min_rms_db": rms(low),
        "total_rms_db": rms(total),
        "possibly_clipped_samples": clipped,
        "dc_offset_percent": mean * 100,
    }


def _blocks(x: np.ndarray):
    for i in range(0, len(x), BLOCK):
        yield x[i : i + BLOCK].astype(np.float64)


def true_peak(x: np.ndarray, rate: int) -> float:
    """Highest level of one channel, between samples too."""
    return max(float(np.abs(x).max()), _true_peak(x, 0, len(x), rate)[0])


def _true_peak(x: np.ndarray, first: int, count: int, rate: int) -> tuple[float, int]:
    """Highest oversampled level of x[first : first + count], and how many of
    those samples exceed full scale within half a sample to either side, as RX
    counts them. The rest of x only feeds the filter."""
    up = 8 if rate < 96000 else 4 if rate < 192000 else 2
    half = up // 2
    # Chosen to reproduce RX's clipped counts, which depend on the filter's ripple.
    window = signal.firwin(2 * 10 * up + 1, 0.95 / up, window=("kaiser", 2.5))
    x = np.pad(x, (1, 0))  # so the first sample has points before it
    first += 1
    peak, clipped = 0.0, 0
    for i in range(first, first + count, BLOCK):
        before = min(CONTEXT, i)
        size = min(BLOCK, first + count - i)
        block = x[i - before : i + size + CONTEXT].astype(np.float64)
        points = np.abs(signal.resample_poly(block, up, 1, window=window))
        # One row per original sample: the points from half a sample before it.
        points = points[before * up - half : (before + size) * up - half]
        highest = points.reshape(size, up).max(axis=1)
        peak = max(peak, float(highest.max()))
        clipped += int(np.count_nonzero(highest > 1.0))
    return peak, clipped


def _rms_range(x: np.ndarray, rate: int) -> tuple[float | None, float | None]:
    """Lowest and highest mean square under a 100 ms Hann window."""
    window = signal.get_window("hann", round(rate * 0.1))
    window /= window.sum()
    n = len(window)
    if len(x) < n:
        return None, None
    low, high = math.inf, 0.0
    for i in range(0, len(x) - n + 1, BLOCK):
        power = np.square(x[i : i + BLOCK + n - 1].astype(np.float64))
        smooth = signal.oaconvolve(power, window, mode="valid")
        # Rounding in the FFT leaves tiny values where there is only silence.
        smooth[smooth < power.max() * 1e-14] = 0.0
        low = min(low, float(smooth.min()))
        high = max(high, float(smooth.max()))
    return low, high


def _loudness(clip: Clip) -> dict:
    result = {
        "max_momentary_lufs": None,
        "max_short_term_lufs": None,
        "integrated_lufs": None,
        "loudness_range_lu": None,
    }
    if clip.data.shape[1] > 2:
        result["note"] = (
            "Loudness is only measured for mono and stereo, because the "
            "channel layout of this file is unknown."
        )
        return result

    steps = _step_power(clip)  # 10 ms each
    momentary = _faded_mean(steps, 40, flat=1 / 2, every=1)
    if len(momentary) > 2:
        # Every 50 ms, from 20 ms in: the steps that came closest to RX on songs.
        momentary = momentary[2::5]
    short_term = _faded_mean(steps, 300, flat=1 / 3, every=40)
    # Integrated loudness keeps BS.1770's plain 400 ms blocks, 100 ms apart.
    blocks = _faded_mean(steps, 40, flat=1, every=10)
    if len(momentary):
        result["max_momentary_lufs"] = _lufs(momentary.max())
        gated = _gate(blocks, -10)
        if len(gated):
            result["integrated_lufs"] = _lufs(gated.mean())
    if len(short_term):
        result["max_short_term_lufs"] = _lufs(short_term.max())
        gated = _gate(short_term, -20)
        if len(gated):
            low, high = np.percentile(10 * np.log10(gated), [10, 95])
            result["loudness_range_lu"] = float(high - low)
    return result


def _step_power(clip: Clip) -> np.ndarray:
    """K-weighted mean square of each full 10 ms step, summed over channels."""
    step = round(clip.rate * 0.01)
    count = len(clip.data) // step
    total = np.zeros(count)
    sos = _k_weighting(clip.rate)
    per_block = max(1, BLOCK // step)
    for c in range(clip.data.shape[1]):
        state = np.zeros((len(sos), 2))
        for k in range(0, count, per_block):
            stop = min(k + per_block, count)
            block = clip.data[k * step : stop * step, c].astype(np.float64)
            y, state = signal.sosfilt(sos, block, zi=state)
            total[k:stop] += np.square(y).reshape(-1, step).mean(axis=1)
    return total


def _k_weighting(rate: int) -> np.ndarray:
    """BS.1770 pre-filter and high-pass, derived for any sample rate."""
    k = math.tan(math.pi * 1681.974450955533 / rate)
    q = 0.7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [
        (vh + vb * k / q + k * k) / a0,
        2 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        1,
        2 * (k * k - 1) / a0,
        (1 - k / q + k * k) / a0,
    ]
    k = math.tan(math.pi * 38.13547087602444 / rate)
    q = 0.5003270373238773
    a0 = 1 + k / q + k * k
    high_pass = [1, -2, 1, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([shelf, high_pass])


def _faded_mean(steps: np.ndarray, n: int, flat: float, every: int) -> np.ndarray:
    """Weighted mean of n steps, moved on by `every` steps at a time. The middle
    `flat` part of the window counts fully; the rest fades to zero as a cosine."""
    if len(steps) < n:
        return np.empty(0)
    window = signal.windows.tukey(2 * n + 1, 1 - flat)[1::2]  # at step centres
    return np.convolve(steps, window / window.sum(), mode="valid")[::every]


def _gate(power: np.ndarray, relative_lu: float) -> np.ndarray:
    """Drop blocks below -70 LUFS, then those far below the average."""
    loud = power[power > 10 ** ((-70 + 0.691) / 10)]
    if not len(loud):
        return loud
    return loud[loud > loud.mean() * 10 ** (relative_lu / 10)]


def _lufs(power: float) -> float | None:
    level = to_db(float(power), power=True)
    return None if level is None else level - 0.691
