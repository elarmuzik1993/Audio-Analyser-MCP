"""Loading audio files and time ranges."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

# Frames x channels: about 69 minutes of 48 kHz stereo, 1.6 GB in memory.
MAX_VALUES = 400_000_000


class RxError(Exception):
    """A problem to explain to the user as is."""


@dataclass
class Clip:
    data: np.ndarray  # float32, [frames, channels]
    rate: int
    start: float
    end: float
    duration: float  # of the whole file


def load(path: str, start: float = 0, end: float | None = None) -> Clip:
    file = Path(path).expanduser()
    if not file.is_file():
        raise RxError(f"File not found: {path}")
    if file.suffix.lower() == ".rxdoc":
        raise RxError(
            "RX documents can only be opened in RX. Export the file as WAV first."
        )
    try:
        with sf.SoundFile(file) as f:
            return _read(f, start, end)
    except sf.LibsndfileError as e:
        raise RxError(f"Can't read this as audio: {path}") from e


def _read(f: sf.SoundFile, start: float, end: float | None) -> Clip:
    rate = f.samplerate
    duration = f.frames / rate
    if not f.frames:
        raise RxError("The file has no audio in it.")
    if end is None or end > duration:
        end = duration
    first = round(start * rate) if math.isfinite(start) else -1
    last = round(end * rate) if math.isfinite(end) else -1
    if not 0 <= first < last:
        raise RxError(
            "Start must come before end, and both must be inside the file, "
            f"which is {duration:.3f} s long."
        )
    if (last - first) * f.channels > MAX_VALUES:
        raise RxError(
            "That is too much audio to measure at once. Pass a shorter start and end."
        )
    f.seek(first)
    data = f.read(last - first, dtype="float32", always_2d=True)
    if not np.isfinite(data).all():
        raise RxError("The file contains invalid samples (NaN or infinity).")
    return Clip(data, rate, start, end, duration)


def to_db(x: float, power: bool = False) -> float | None:
    """Level in dB, or None for silence."""
    return (10 if power else 20) * math.log10(x) if x > 0 else None
