"""Converting a saved file to a new WAV, FLAC or MP3."""

import math
import re
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .audio import AudioError, load
from .statistics import true_peak

EXPORT_DIR = Path.home() / "Music" / "Audio Analyzer Exports"
BLOCK = 1 << 20  # frames per write
HEADROOM = 10 ** (-0.05 / 20)  # so lowering an MP3 rarely needs a second try
AUDIBLE = 20000  # Hz kept at full level when the sample rate changes
STOP_DB = 120  # how far anything the new sample rate can't hold is reduced

FORMATS = {
    "wav": {"format": "WAV"},
    "flac": {"format": "FLAC"},
    # The lowest compression level is 320 kbps. The encoder's own quality setting
    # can't be reached from here, but its slowest came no closer to the original.
    "mp3": {
        "format": "MP3",
        "subtype": "MPEG_LAYER_III",
        "bitrate_mode": "CONSTANT",
        "compression_level": 0.0,
    },
}
# Lower MP3 sample rates can't reach 320 kbps.
MP3_RATES = (32000, 44100, 48000)
BIT_DEPTHS = (16, 24)
SAMPLE_RATES = (44100, 48000)
RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)


def export_audio(
    path: str,
    format: str,
    name: str | None = None,
    start: float = 0,
    end: float | None = None,
    bit_depth: int = 24,
    sample_rate: int | None = None,
    avoid_clipping: bool = False,
) -> dict:
    if format not in FORMATS:
        raise AudioError("format must be wav, flac or mp3.")
    if bit_depth not in BIT_DEPTHS:
        raise AudioError("bit_depth must be 16 or 24.")
    if sample_rate not in (None, *SAMPLE_RATES):
        raise AudioError("sample_rate must be 44100 or 48000.")
    stem = _stem(Path(path).stem if name is None else name, format)
    clip = load(path, start, end)
    data, rate = clip.data, clip.rate
    if format == "mp3":
        if data.shape[1] > 2:
            raise AudioError("MP3 supports mono or stereo only.")
        if sample_rate is None and rate not in MP3_RATES:
            sample_rate = 44100 if rate % 11025 == 0 else 48000
    if sample_rate not in (None, rate):
        data, rate = _resample(data, rate, sample_rate), sample_rate

    temporary = EXPORT_DIR / f"{uuid.uuid4().hex}.partial"
    try:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        if format == "mp3":
            gain, clipped, dithered = _write_mp3(temporary, data, rate), 0, False
        else:
            peak = _peak(data, rate) if avoid_clipping else 1.0
            gain = (1 - 1e-7) / peak if peak > 1 else 1.0  # just under full scale
            dithered = bit_depth == 16 and not _fits_16_bit(data, gain)
            clipped = _write(temporary, data, rate, format, bit_depth, gain, dithered)
        target = _publish(temporary, stem, format)
    except (OSError, sf.LibsndfileError) as e:
        raise AudioError(f"Could not write the export: {e}") from e
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(target),
        "format": format,
        "sample_rate": rate,
        "bit_depth": None if format == "mp3" else bit_depth,
        "dithered": dithered,
        "duration": len(data) / rate,
        "level_change_db": round(20 * math.log10(gain), 2) if gain < 1 else 0.0,
        "clipped_samples": clipped,
    }


def _stem(name: str, format: str) -> str:
    stem = name.strip()
    if stem.lower().endswith("." + format):
        stem = stem[: -len(format) - 1]
    if (
        not stem.strip(". ")
        or stem[-1] in ". "
        or re.search(r'[\\/:*?"<>|\x00-\x1f]', stem)
        or RESERVED.fullmatch(stem)
    ):
        raise AudioError('Use a plain file name without \\ / : * ? " < > |.')
    return stem


def _resample(data: np.ndarray, rate: int, target: int) -> np.ndarray:
    """Change the sample rate, flat up to 20 kHz and with nothing folded back."""
    common = math.gcd(rate, target)
    up, down = target // common, rate // common
    limit = min(rate, target) / 2
    keep = min(AUDIBLE, limit * AUDIBLE / 22050)
    inside = rate * up  # the filter runs at this rate
    taps, beta = signal.kaiserord(STOP_DB, (limit - keep) / (inside / 2))
    window = signal.firwin(
        taps | 1, (keep + limit) / 2, window=("kaiser", beta), fs=inside
    )
    columns = [
        signal.resample_poly(x.astype(np.float64), up, down, window=window)
        for x in data.T
    ]
    return np.column_stack(columns).astype(np.float32)


def _peak(data: np.ndarray, rate: int) -> float:
    """Highest true peak of any channel, or 1 if it is lower than that."""
    return max(1.0, *(true_peak(x, rate) for x in data.T))


def _fits_16_bit(data: np.ndarray, gain: float) -> bool:
    """Whether 16 bits hold these samples exactly, so that dither would only add
    noise."""
    if gain != 1:
        return False
    return all(
        np.array_equal(whole, np.rint(whole))
        for whole in (data[i : i + BLOCK] * 32768 for i in range(0, len(data), BLOCK))
    )


def _write_mp3(file: Path, data: np.ndarray, rate: int) -> float:
    """Write the MP3 and return the gain used. Encoding moves the peaks, so they
    are measured in the result, and it is made again a little lower if they are
    over full scale."""
    gain = 1.0
    while True:
        with sf.SoundFile(
            file, "w", samplerate=rate, channels=data.shape[1], **FORMATS["mp3"]
        ) as f:
            for i in range(0, len(data), BLOCK):
                f.write(data[i : i + BLOCK] * np.float32(gain))
        encoded, _ = sf.read(file, dtype="float32", always_2d=True)
        peak = _peak(encoded, rate) if len(encoded) else 1.0
        if peak <= 1:
            return gain
        gain *= HEADROOM / peak


def _write(
    file: Path,
    data: np.ndarray,
    rate: int,
    format: str,
    bit_depth: int,
    gain: float,
    dithered: bool,
) -> int:
    """Write WAV or FLAC and return how many samples were over full scale."""
    full_scale = 1 << (bit_depth - 1)
    rng = np.random.default_rng()
    clipped = 0
    with sf.SoundFile(
        file,
        "w",
        samplerate=rate,
        channels=data.shape[1],
        subtype=f"PCM_{bit_depth}",
        **FORMATS[format],
    ) as f:
        for i in range(0, len(data), BLOCK):
            block = data[i : i + BLOCK].astype(np.float64) * gain
            clipped += int(np.count_nonzero(np.abs(block) > 1.0))
            # Converted here so sources that fit come out bit for bit the same.
            whole = block * full_scale
            if dithered:  # TPDF: two even random values, each one step wide
                whole += rng.random(whole.shape) - rng.random(whole.shape)
            whole = np.clip(np.rint(whole), -full_scale, full_scale - 1)
            f.write(whole.astype(np.int32) << (32 - bit_depth))
    return clipped


def _publish(temporary: Path, stem: str, format: str) -> Path:
    """Move the finished file to the first free name."""
    n = 1
    while True:
        suffix = "" if n == 1 else f" ({n})"
        target = EXPORT_DIR / f"{stem}{suffix}.{format}"
        try:
            # Claims the name first: outside Windows, a rename replaces what is there.
            target.touch(exist_ok=False)
        except FileExistsError:
            n += 1
            continue
        try:
            return temporary.replace(target)
        except OSError:
            target.unlink(missing_ok=True)
            raise
