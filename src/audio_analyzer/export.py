"""Converting a saved file to a new WAV, FLAC or MP3."""

import math
import re
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .audio import AudioError, load

EXPORT_DIR = Path.home() / "Music" / "Audio Analyzer Exports"
BLOCK = 1 << 20  # frames per write
FULL_SCALE = 1 << 23  # 24-bit

FORMATS = {
    "wav": {"format": "WAV", "subtype": "PCM_24"},
    "flac": {"format": "FLAC", "subtype": "PCM_24"},
    # The lowest compression level is 320 kbps.
    "mp3": {
        "format": "MP3",
        "subtype": "MPEG_LAYER_III",
        "bitrate_mode": "CONSTANT",
        "compression_level": 0.0,
    },
}
# Lower MP3 sample rates can't reach 320 kbps.
MP3_RATES = (32000, 44100, 48000)
RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)


def export_audio(
    path: str,
    format: str,
    name: str | None = None,
    start: float = 0,
    end: float | None = None,
) -> dict:
    if format not in FORMATS:
        raise AudioError("format must be wav, flac or mp3.")
    stem = _stem(Path(path).stem if name is None else name, format)
    clip = load(path, start, end)
    data, rate = clip.data, clip.rate
    if format == "mp3":
        if data.shape[1] > 2:
            raise AudioError("MP3 supports mono or stereo only.")
        if rate not in MP3_RATES:
            data, rate = _resample(data, rate)

    temporary = EXPORT_DIR / f"{uuid.uuid4().hex}.partial"
    try:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        clipped = _write(temporary, data, rate, format)
        target = _publish(temporary, stem, format)
    except (OSError, sf.LibsndfileError) as e:
        raise AudioError(f"Could not write the export: {e}") from e
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(target),
        "format": format,
        "sample_rate": rate,
        "duration": len(data) / rate,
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


def _resample(data: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    target = 44100 if rate % 11025 == 0 else 48000
    common = math.gcd(rate, target)
    return signal.resample_poly(data, target // common, rate // common), target


def _write(file: Path, data: np.ndarray, rate: int, format: str) -> int:
    """Write the audio and return how many samples were over full scale."""
    clipped = 0
    with sf.SoundFile(
        file, "w", samplerate=rate, channels=data.shape[1], **FORMATS[format]
    ) as f:
        for i in range(0, len(data), BLOCK):
            block = data[i : i + BLOCK]
            clipped += int(np.count_nonzero(np.abs(block) > 1.0))
            if format == "mp3":
                f.write(np.clip(block, -1.0, 1.0))
            else:
                # Converted here so 24-bit sources come out bit for bit the same.
                whole = np.rint(block.astype(np.float64) * FULL_SCALE)
                whole = np.clip(whole, -FULL_SCALE, FULL_SCALE - 1)
                f.write(whole.astype(np.int32) << 8)
    return clipped


def _publish(temporary: Path, stem: str, format: str) -> Path:
    """Move the finished file to the first free name."""
    n = 1
    while True:
        suffix = "" if n == 1 else f" ({n})"
        target = EXPORT_DIR / f"{stem}{suffix}.{format}"
        try:
            return temporary.rename(target)  # on Windows, fails if target exists
        except FileExistsError:
            n += 1
