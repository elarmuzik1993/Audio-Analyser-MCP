"""What changed between two versions of a song."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import signal

from .audio import AudioError, Clip, load
from .statistics import waveform_statistics
from .stereo import EDGES, FLOOR, band_powers, describe, level_db, ratio_db

STEPS = 16  # sixteenth notes in a 4/4 bar
HIT = 0.08  # seconds measured from the start of each step
ORDER = 8  # steep, so loud bass does not leak into the band above it
MARGIN = 1  # seconds read around a range, so its ends are not heard as clicks
MAX_HITS = 1200  # seconds: longer ranges need too much memory
LINE_UP_RATE = 4000  # Hz, enough to line two versions up within a millisecond
LINE_UP_LENGTH = 60  # seconds listened to
MAX_OFFSET = 5  # seconds
CLEARLY_BETTER = 0.95  # a loop also matches itself a bar later


def compare(
    before: str,
    after: str,
    tempo: float | None = None,
    start: float = 0,
    end: float | None = None,
) -> dict:
    if tempo is not None and not 40 <= tempo <= 300:
        raise AudioError("tempo must be from 40 to 300 beats per minute.")
    offset = _offset(before, after, start, end)
    ranges = [
        (before, start, end),
        (after, max(0.0, start + offset), None if end is None else end + offset),
    ]
    with ThreadPoolExecutor(2) as pool:
        loudness = list(pool.map(lambda r: _loudness(*r), ranges))
        clips = list(pool.map(lambda r: load(*r), ranges))
        bands = [band_powers(clip)[1] for clip in clips]
        hits = _hits(ranges, clips, tempo, start, offset, pool) if tempo else None
    return {
        "before": before,
        "after": after,
        "start": clips[0].start,
        "end": clips[0].end,
        "offset_seconds": round(offset, 4),
        "loudness": {
            "before": loudness[0],
            "after": loudness[1],
            "change": {k: _change(v, loudness[1][k]) for k, v in loudness[0].items()},
        },
        "bands": [
            {
                "low_hz": low,
                "high_hz": high,
                "change_db": _power_change(a.level, b.level),
                "before": _stereo(clips[0], a),
                "after": _stereo(clips[1], b),
            }
            for (low, high, a), (_, _, b) in zip(*bands)
        ],
        "hits": hits,
    }


def _loudness(path: str, start: float, end: float | None) -> dict:
    measured = waveform_statistics(path, start, end)
    channels = measured["channels"]
    peaks = [c["true_peak_db"] for c in channels if c["true_peak_db"] is not None]
    values = {
        **(measured["loudness"] or {}),
        "true_peak_db": max(peaks, default=None),
        "possibly_clipped_samples": sum(
            c["possibly_clipped_samples"] for c in channels
        ),
    }
    return {k: v if v is None else round(v, 2) for k, v in values.items()}


def _change(before: float | None, after: float | None) -> float | None:
    return None if None in (before, after) else round(after - before, 2)


def _power_change(before: float, after: float) -> float | None:
    return ratio_db(after, before) if min(before, after) >= FLOOR else None


def _stereo(clip: Clip, powers) -> dict | None:
    if clip.data.shape[1] != 2:
        return None
    values = describe(powers)
    return {k: values[k] for k in ("balance_db", "side_vs_mid_db", "mono_loss_db")}


def _offset(before: str, after: str, start: float, end: float | None) -> float:
    """Seconds by which the music in after comes later than in before."""
    stop = start + LINE_UP_LENGTH
    stop = stop if end is None else min(stop, end)
    a, b = (_small(load(path, start, stop)) for path in (before, after))
    match = signal.correlate(b, a, method="fft")
    lags = signal.correlation_lags(len(b), len(a))
    near = np.abs(lags) <= MAX_OFFSET * LINE_UP_RATE
    match, lags = match[near], lags[near]
    best = int(np.argmax(match))
    if match[lags == 0][0] >= CLEARLY_BETTER * match[best]:
        return 0.0
    return float(lags[best]) / LINE_UP_RATE


def _small(clip: Clip) -> np.ndarray:
    shared = math.gcd(clip.rate, LINE_UP_RATE)
    return signal.resample_poly(
        clip.data.mean(axis=1, dtype=np.float64),
        LINE_UP_RATE // shared,
        clip.rate // shared,
    )


def _hits(ranges, clips, tempo, start: float, offset: float, pool) -> dict:
    """Level at each sixteenth note of the bar, averaged over all bars."""
    length = clips[0].end - start
    step = 60 / tempo / 4
    bars = math.floor(length / (step * STEPS) + 1e-3)
    if bars < 1:
        raise AudioError("The range is shorter than one bar at this tempo.")
    if length > MAX_HITS:
        raise AudioError(
            "Comparing hits works on up to 20 minutes. Pass a shorter start and end."
        )
    top = min(c.rate for c in clips) / 2
    bands = [(a, b) for a, b in zip(EDGES, EDGES[1:]) if b < top]
    # Where each hit starts, in seconds of its own file, kept only if in both.
    times = start + np.arange(bars * STEPS).reshape(bars, STEPS) * step
    window = min(HIT, step)
    inside = np.ones_like(times, bool)
    for clip, shift in zip(clips, (0.0, offset)):
        inside &= times + shift >= clip.start - 1e-6
        inside &= times + shift + window <= clip.end + 1e-3

    wide = [
        load(path, max(0.0, clip.start - MARGIN), clip.end + MARGIN)
        for (path, _, _), clip in zip(ranges, clips)
    ]

    def measure(job):
        clip, shift, band = job
        starts = np.round((times + shift - clip.start) * clip.rate).astype(int)
        return _hit_powers(clip, band, starts, inside, round(window * clip.rate))

    jobs = [
        (clip, shift, band)
        for clip, shift in zip(wide, (0.0, offset))
        for band in bands
    ]
    powers = np.array(list(pool.map(measure, jobs))).reshape(2, len(bands), STEPS)
    return {
        "tempo": tempo,
        "bars": bars,
        "bands": [{"low_hz": a, "high_hz": b} for a, b in bands],
        "steps": [
            {
                "step": s + 1,
                "before_db": [level_db(p) if p >= FLOOR else None for p in old],
                "change_db": [_power_change(p, q) for p, q in zip(old, new)],
            }
            for s, (old, new) in enumerate(zip(powers[0].T, powers[1].T))
        ],
    }


def _hit_powers(clip: Clip, band, starts, inside, count: int) -> np.ndarray:
    """Average power of each step, with a full-scale sine at 0 dB."""
    sos = signal.butter(ORDER, band, "band", fs=clip.rate, output="sos")
    x = signal.sosfiltfilt(sos, clip.data.mean(axis=1, dtype=np.float64))
    totals = np.zeros(STEPS)
    for s in range(STEPS):
        hits = [x[max(0, i) : i + count] for i in starts[inside[:, s], s]]
        if hits:
            totals[s] = np.mean([np.mean(np.square(h)) for h in hits]) * 2
    return totals
