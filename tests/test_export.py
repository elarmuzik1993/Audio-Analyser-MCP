from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_analyzer import export
from audio_analyzer.audio import AudioError
from audio_analyzer.export import export_audio
from audio_analyzer.statistics import true_peak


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


def test_exporting_an_export_keeps_it(make_wav, sine):
    first = Path(
        export_audio(str(make_wav("Song.wav", sine(440, -6, 1))), "wav")["path"]
    )
    before = first.read_bytes()
    second = Path(export_audio(str(first), "wav", bit_depth=16)["path"])
    assert second.name == "Song (2).wav"
    assert first.read_bytes() == before


def test_failed_move_leaves_nothing(make_wav, sine, out, monkeypatch):
    source = str(make_wav("Song.wav", sine(440, -6, 1)))

    def fail(*args):
        raise OSError("file in use")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(AudioError, match="file in use"):
        export_audio(source, "wav")
    assert list(out.iterdir()) == []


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


def tone_db(x, hz, rate):
    """Level of a tone, with a full-scale sine at 0 dB."""
    window = np.hanning(len(x))
    turns = np.exp(-2j * np.pi * hz * np.arange(len(x)) / rate)
    return 20 * np.log10(2 * np.abs(np.sum(x * window * turns)) / window.sum() + 1e-12)


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_16_bit_keeps_detail_below_its_smallest_step(make_wav, sine, fmt):
    # At -100 dB, plain rounding would leave silence.
    source = make_wav("Song.wav", sine(1000, -100, 10), subtype="PCM_24")
    result = export_audio(str(source), fmt, bit_depth=16)
    assert sf.info(result["path"]).subtype == "PCM_16"
    assert (result["bit_depth"], result["dithered"]) == (16, True)
    x, rate = sf.read(result["path"])
    assert tone_db(x, 1000, rate) == pytest.approx(-100, abs=1)
    assert tone_db(x, 3000, rate) < -120


def test_dither_noise_is_tpdf(make_wav):
    x = np.random.default_rng(1).normal(0, 0.1, (96000, 2))
    source = make_wav("Song.wav", x)
    y, _ = sf.read(export_audio(str(source), "wav", bit_depth=16)["path"])
    error = (y - x) * 32768
    assert np.sqrt(np.mean(error**2)) == pytest.approx(0.5, abs=0.01)
    assert abs(np.corrcoef(error.T)[0, 1]) < 0.02
    # Its size must not follow the music, which is what plain rounding gets wrong.
    fraction = np.abs(x * 32768 - np.rint(x * 32768))
    near, far = error[fraction < 0.1], error[fraction > 0.4]
    assert np.std(near) == pytest.approx(np.std(far), abs=0.02)


@pytest.mark.parametrize("depth", [16, 24])
def test_16_bit_source_is_exact(make_wav, sine, depth):
    source = make_wav("Song.wav", sine(440, 0, 1), 44100, "PCM_16")
    result = export_audio(str(source), "flac", bit_depth=depth)
    assert result["dithered"] is False
    a, _ = sf.read(source, dtype="int32")
    b, _ = sf.read(result["path"], dtype="int32")
    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "rate, target", [(96000, 44100), (48000, 44100), (192000, 48000), (44100, 48000)]
)
def test_sample_rate_keeps_the_highs(make_wav, sine, rate, target):
    source = make_wav("Song.wav", sine(19500, -6, 2, rate), rate)
    result = export_audio(str(source), "wav", sample_rate=target)
    x, got = sf.read(result["path"])
    assert got == result["sample_rate"] == target
    assert len(x) == 2 * target
    assert tone_db(x, 19500, target) == pytest.approx(-6, abs=0.01)


@pytest.mark.parametrize("hz", [22500, 25000, 40000])
def test_sample_rate_leaves_no_false_tones(make_wav, sine, hz):
    source = make_wav("Song.wav", sine(hz, -6, 2, 96000), 96000)
    x, _ = sf.read(export_audio(str(source), "wav", sample_rate=44100)["path"])
    middle = x[4410:-4410]  # the tone's sudden start and end are real clicks
    assert 20 * np.log10(np.abs(middle).max() + 1e-12) < -110


def test_mp3_peaks_stay_under_full_scale(make_wav):
    noise = np.random.default_rng(1).normal(0, 1, (5 * 44100, 2))
    source = make_wav("Song.wav", np.clip(noise, -1, 1), 44100, "PCM_24")
    result = export_audio(str(source), "mp3")
    assert -12 < result["level_change_db"] < 0  # noise is an extreme case
    assert result["clipped_samples"] == 0
    x, rate = sf.read(result["path"], dtype="float32")
    peaks = [true_peak(x[:, c], rate) for c in (0, 1)]
    assert 0.9 < max(peaks) <= 1


def test_mp3_level_is_kept_when_peaks_are_safe(make_wav, sine):
    result = export_audio(str(make_wav("Song.wav", sine(440, -6, 3))), "mp3")
    assert result["level_change_db"] == 0
    x, rate = sf.read(result["path"])
    assert tone_db(x[rate : 2 * rate], 440, rate) == pytest.approx(-6, abs=0.05)


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_avoid_clipping(make_wav, sine, fmt):
    source = str(make_wav("Song.wav", sine(440, 6, 1)))
    result = export_audio(source, fmt, avoid_clipping=True)
    assert result["clipped_samples"] == 0
    assert result["level_change_db"] == pytest.approx(-6, abs=0.05)
    x, rate = sf.read(result["path"])
    assert tone_db(x, 440, rate) == pytest.approx(0, abs=0.05)


def test_avoid_clipping_leaves_a_safe_file_exact(make_wav, sine):
    source = make_wav("Song.wav", sine(440, -1, 1), 44100, "PCM_24")
    result = export_audio(str(source), "wav", avoid_clipping=True)
    assert result["level_change_db"] == 0
    a, _ = sf.read(source, dtype="int32")
    b, _ = sf.read(result["path"], dtype="int32")
    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "options, message",
    [({"bit_depth": 20}, "bit_depth"), ({"sample_rate": 22050}, "sample_rate")],
)
def test_bad_options(make_wav, sine, out, options, message):
    source = str(make_wav("Song.wav", sine(440, -6, 1)))
    with pytest.raises(AudioError, match=message):
        export_audio(source, "wav", **options)
    assert not out.exists()
