"""Loading audio files and time ranges."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

# Frames x channels: about 69 minutes of 48 kHz stereo, 1.6 GB in memory.
MAX_VALUES = 400_000_000
# Frames read around a range, so filters don't see a jump where it was cut.
CONTEXT = 64
# Seconds an MP3's stated length may be off, since many files only allow a guess.
MP3_SLACK = 0.5
# Samples an MP3 encoder and decoder add at the start, which RX leaves out: 576
# from the encoder, 529 from the decoder.
ENCODER_DELAY, DECODER_DELAY = 576, 529
MPEG1_KBPS = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
MPEG2_KBPS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)


class AudioError(Exception):
    """A problem to explain to the user as is."""


@dataclass
class Clip:
    data: np.ndarray  # float32, [frames, channels]
    rate: int
    start: float
    end: float
    duration: float  # of the whole file
    padded: np.ndarray  # data with up to CONTEXT frames of the file on each side
    lead: int  # frames in padded before data starts


def load(path: str, start: float = 0, end: float | None = None) -> Clip:
    file = Path(path).expanduser()
    if not file.is_file():
        raise AudioError(f"File not found: {path}")
    if file.suffix.lower() == ".rxdoc":
        raise AudioError(
            "RX documents can only be opened in RX. Export the file as WAV first."
        )
    try:
        with sf.SoundFile(file) as f:
            return _read(f, start, end)
    except sf.LibsndfileError as e:
        raise AudioError(f"Can't read this as audio: {path}") from e


def _read(f: sf.SoundFile, start: float, end: float | None) -> Clip:
    rate = f.samplerate
    raw = Path(f.name).read_bytes() if f.format == "MP3" else None
    skip = _mp3_lead_in(raw) if raw else 0  # the reader's frames before 0 s
    duration = max(0, f.frames - skip) / rate
    if not duration:
        raise AudioError("The file has no audio in it.")
    if end is None or end > duration:
        end = duration
    first = round(start * rate) if math.isfinite(start) else -1
    last = round(end * rate) if math.isfinite(end) else -1
    if not 0 <= first < last:
        raise AudioError(
            "Start must come before end, and both must be inside the file, "
            f"which is {duration:.3f} s long."
        )
    if (last - first) * f.channels > MAX_VALUES:
        raise AudioError(
            "That is too much audio to measure at once. Pass a shorter start and end."
        )
    music = _mp3_seconds(raw) if raw else duration
    if music > duration + MP3_SLACK:
        raise AudioError(
            "This MP3 doesn't store its length correctly, so part of it would be "
            "missed. Open it in RX, export it as WAV and use that file."
        )
    lead = min(CONTEXT, first)
    count = lead + last - first + CONTEXT
    at = skip + first - lead
    padded = _frames(f, at, count)
    if not len(padded):
        # The reader gives up on data after the music, so stop where that begins.
        padded = _frames(f, at, round(music * rate) - at)
    data = padded[lead : lead + last - first]
    missing = last - first - len(data)
    if len(data) and 0 < missing <= MP3_SLACK * rate and f.format == "MP3":
        # The length was a guess that counted tags after the music. This is the end.
        end = duration = (first + len(data)) / rate
    elif missing:
        raise AudioError(
            f"The file ends early: audio is missing before {end:.1f} s. It may be "
            "damaged or incomplete. An earlier range may still work."
        )
    if not np.isfinite(padded).all():
        raise AudioError("The file contains invalid samples (NaN or infinity).")
    return Clip(data, rate, start, end, duration, padded, lead)


def _frames(f: sf.SoundFile, first: int, count: int) -> np.ndarray:
    """Up to count frames, or none if the file can't be read there."""
    try:
        f.seek(first)
        return f.read(max(0, count), "float32", always_2d=True)
    except sf.LibsndfileError:
        return np.empty((0, f.channels), np.float32)


def _mp3_start(raw: bytes) -> int:
    """Where the MP3's frames begin, after an ID3 tag if there is one."""
    if raw[:3] != b"ID3" or len(raw) <= 10:
        return 0
    a, b, c, d = raw[6:10]
    return 10 + (a << 21 | b << 14 | c << 7 | d)


def _mp3_lead_in(raw: bytes) -> int:
    """Samples of encoder and decoder delay that the reader leaves in. It removes
    the delay stated in the encoder's tag, and nothing when there is no tag."""
    i = _mp3_start(raw)
    head = raw[i : i + 200]
    tag = max(head.find(b"Xing"), head.find(b"Info"))
    if tag < 0:
        return ENCODER_DELAY + DECODER_DELAY
    # The tag's optional fields: frame count, size, seek table and quality.
    fields = int.from_bytes(head[tag + 4 : tag + 8], "big")
    sizes = (4, 4, 100, 4)
    encoder = i + tag + 8 + sum(n for k, n in enumerate(sizes) if fields >> k & 1)
    stated = int.from_bytes(raw[encoder + 21 : encoder + 23], "big") >> 4
    return max(0, ENCODER_DELAY - stated)


def _mp3_seconds(raw: bytes) -> float:
    """Length found by walking the MP3's frames, up to the first break in them."""
    i = _mp3_start(raw)
    seconds = 0.0
    while i + 4 <= len(raw):
        sync, info, rates, _ = raw[i : i + 4]
        version = info >> 3 & 3  # 3: MPEG 1, 2: MPEG 2, 0: MPEG 2.5
        bitrate, rate = rates >> 4, rates >> 2 & 3
        is_layer_3 = info >> 1 & 3 == 1
        if sync != 0xFF or info < 0xE0 or version == 1 or not is_layer_3:
            break
        if bitrate in (0, 15) or rate == 3:
            break
        hz = (44100, 48000, 32000)[rate] >> {3: 0, 2: 1, 0: 2}[version]
        samples = 1152 if version == 3 else 576
        kbps = (MPEG1_KBPS if version == 3 else MPEG2_KBPS)[bitrate - 1]
        i += samples // 8 * kbps * 1000 // hz + (rates >> 1 & 1)
        seconds += samples / hz
    return seconds


def to_db(x: float, power: bool = False) -> float | None:
    """Level in dB, or None for silence."""
    return (10 if power else 20) * math.log10(x) if x > 0 else None
