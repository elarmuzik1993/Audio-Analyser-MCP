import numpy as np
import pytest

from rx_editor_mcp import audio
from rx_editor_mcp.audio import RxError, load, to_db


def test_load_range(make_wav, sine):
    path = make_wav("a.wav", sine(440, -6, 10))
    clip = load(str(path), 2, 5)
    assert clip.data.shape == (3 * 48000, 1)
    assert clip.data.dtype == np.float32
    assert (clip.rate, clip.start, clip.end, clip.duration) == (48000, 2, 5, 10)


@pytest.mark.parametrize(
    "name, subtype",
    [
        ("a.wav", "PCM_24"),
        ("a.aiff", "PCM_16"),
        ("a.flac", "PCM_24"),
        ("a.mp3", "MPEG_LAYER_III"),
    ],
)
def test_formats(make_wav, sine, name, subtype):
    clip = load(str(make_wav(name, sine(440, -6, 1), subtype=subtype)))
    assert clip.duration == pytest.approx(1, abs=0.1)
    assert np.abs(clip.data).max() == pytest.approx(0.5, abs=0.02)


def test_accented_name(make_wav, sine):
    assert load(str(make_wav("Été mix ø.wav", sine(440, -6, 1)))).duration == 1


def test_float_above_full_scale(make_wav):
    assert load(str(make_wav("a.wav", np.array([0.0, 1.5])))).data.max() == 1.5


def test_rxdoc(tmp_path):
    path = tmp_path / "a.rxdoc"
    path.write_bytes(b"x")
    with pytest.raises(RxError) as e:
        load(str(path))
    assert str(e.value) == (
        "RX documents can only be opened in RX. Export the file as WAV first."
    )


def test_missing(tmp_path):
    path = tmp_path / "nope.wav"
    with pytest.raises(RxError) as e:
        load(str(path))
    assert str(e.value) == f"File not found: {path}"


def test_not_audio(tmp_path):
    path = tmp_path / "a.wav"
    path.write_text("hello")
    with pytest.raises(RxError) as e:
        load(str(path))
    assert str(e.value) == f"Can't read this as audio: {path}"


@pytest.mark.parametrize(
    "start, end", [(5, 2), (2, 2), (-1, 3), (10, None), (11, 12), (float("nan"), None)]
)
def test_bad_range(make_wav, sine, start, end):
    path = make_wav("a.wav", sine(440, -6, 10))
    with pytest.raises(RxError, match="10.000 s long"):
        load(str(path), start, end)


def test_end_past_file(make_wav, sine):
    assert load(str(make_wav("a.wav", sine(440, -6, 10))), 5, 99).end == 10


def test_too_large(make_wav, sine, monkeypatch):
    path = make_wav("a.wav", sine(440, -6, 10))
    monkeypatch.setattr(audio, "MAX_VALUES", 48000 * 5)
    with pytest.raises(RxError, match="shorter start and end"):
        load(str(path))
    assert load(str(path), 0, 4).end == 4


def test_empty_file(make_wav):
    with pytest.raises(RxError, match="no audio"):
        load(str(make_wav("a.wav", np.zeros(0))))


def test_invalid_samples(make_wav):
    with pytest.raises(RxError, match="invalid samples"):
        load(str(make_wav("a.wav", np.array([0.0, np.nan]))))


def test_to_db():
    assert to_db(1.0) == 0
    assert to_db(0.1) == pytest.approx(-20)
    assert to_db(0.1, power=True) == pytest.approx(-10)
    assert to_db(0.0) is None
