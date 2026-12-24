from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_analyzer import export
from audio_analyzer.audio import AudioError
from audio_analyzer.export import export_audio


@pytest.fixture(autouse=True)
def out(tmp_path, monkeypatch):
    folder = tmp_path / "out"
    monkeypatch.setattr(export, "EXPORT_DIR", folder)
    return folder


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_24_bit_is_exact(make_wav, sine, fmt):
    source = make_wav("Song.wav", sine(440, -6, 1), 44100, "PCM_24")
    result = export_audio(str(source), fmt)
    info = sf.info(result["path"])
    assert (info.subtype, info.samplerate) == ("PCM_24", 44100)
    assert Path(result["path"]).name == f"Song.{fmt}"
    a, _ = sf.read(source, dtype="int32")
    b, _ = sf.read(result["path"], dtype="int32")
    assert np.array_equal(a, b)


def test_mp3_320(make_wav, sine):
    x = np.column_stack([sine(440, -6, 10), sine(660, -6, 10)])
    result = export_audio(str(make_wav("Song.wav", x)), "mp3")
    assert Path(result["path"]).stat().st_size == pytest.approx(400_000, rel=0.05)


@pytest.mark.parametrize(
    "rate, expected", [(96000, 48000), (88200, 44100), (22050, 44100)]
)
def test_mp3_resamples(make_wav, sine, rate, expected):
    source = make_wav("Song.wav", sine(440, -6, 2, rate), rate)
    result = export_audio(str(source), "mp3")
    info = sf.info(result["path"])
    assert info.samplerate == result["sample_rate"] == expected
    assert info.duration == pytest.approx(2, abs=0.1)
    x, _ = sf.read(result["path"])
    peak = np.argmax(np.abs(np.fft.rfft(x))) * expected / len(x)
    assert peak == pytest.approx(440, abs=1)


def test_never_overwrites(make_wav, sine):
    source = str(make_wav("Song.wav", sine(440, -6, 1)))
    first = Path(export_audio(source, "wav")["path"])
    before = first.read_bytes()
    second = Path(export_audio(source, "wav", end=0.5)["path"])
    assert second.name == "Song (2).wav"
    assert first.read_bytes() == before


def test_source_untouched(make_wav, sine):
    source = make_wav("Song.wav", sine(440, -6, 1))
    before = source.read_bytes()
    export_audio(str(source), "mp3")
    assert source.read_bytes() == before


def test_range(make_wav, sine):
    source = str(make_wav("Song.wav", sine(440, -6, 10)))
    result = export_audio(source, "wav", start=2, end=5)
    assert result["duration"] == sf.info(result["path"]).duration == 3


def test_reports_clipping(make_wav):
    source = str(make_wav("Song.wav", np.array([0.0, 1.0, 1.5, -1.5, 0.5])))
    result = export_audio(source, "wav")
    x, _ = sf.read(result["path"])
    assert result["clipped_samples"] == 2
    assert x == pytest.approx([0, 1, 1, -1, 0.5], abs=1e-6)


def test_custom_name(make_wav, sine):
    source = str(make_wav("Song.wav", sine(440, -6, 1)))
    assert Path(export_audio(source, "wav", "Été 1")["path"]).name == "Été 1.wav"
    assert Path(export_audio(source, "wav", "Mix.wav")["path"]).name == "Mix.wav"


@pytest.mark.parametrize(
    "name", ["", " ", ".", "..", "a/b", "a\\b", "a:b", "a?", "a\nb", "CON", "nul.x"]
)
def test_bad_names(make_wav, sine, out, name):
    source = str(make_wav("Song.wav", sine(440, -6, 1)))
    with pytest.raises(AudioError) as e:
        export_audio(source, "wav", name)
    assert str(e.value) == 'Use a plain file name without \\ / : * ? " < > |.'
    assert not out.exists()


def test_bad_format(make_wav, sine):
    with pytest.raises(AudioError, match="wav, flac or mp3"):
        export_audio(str(make_wav("Song.wav", sine(440, -6, 1))), "ogg")


def test_mp3_multichannel(make_wav, sine):
    source = make_wav("Song.wav", np.column_stack([sine(440, -6, 1)] * 6))
    with pytest.raises(AudioError) as e:
        export_audio(str(source), "mp3")
    assert str(e.value) == "MP3 supports mono or stereo only."


def test_failed_write(make_wav, sine, out, monkeypatch):
    source = str(make_wav("Song.wav", sine(440, -6, 1)))

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(sf.SoundFile, "write", fail)
    with pytest.raises(AudioError, match="disk full"):
        export_audio(source, "wav")
    assert list(out.iterdir()) == []
