import numpy as np
import pytest
import soundfile as sf

from audio_analyzer import audio
from audio_analyzer.audio import AudioError, load, to_db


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
    with pytest.raises(AudioError) as e:
        load(str(path))
    assert str(e.value) == (
        "RX documents can only be opened in RX. Export the file as WAV first."
    )


def test_missing(tmp_path):
    path = tmp_path / "nope.wav"
    with pytest.raises(AudioError) as e:
        load(str(path))
    assert str(e.value) == f"File not found: {path}"


def test_not_audio(tmp_path):
    path = tmp_path / "a.wav"
    path.write_text("hello")
    with pytest.raises(AudioError) as e:
        load(str(path))
    assert str(e.value) == f"Can't read this as audio: {path}"


@pytest.mark.parametrize(
    "start, end", [(5, 2), (2, 2), (-1, 3), (10, None), (11, 12), (float("nan"), None)]
)
def test_bad_range(make_wav, sine, start, end):
    path = make_wav("a.wav", sine(440, -6, 10))
    with pytest.raises(AudioError, match="10.000 s long"):
        load(str(path), start, end)


def test_end_past_file(make_wav, sine):
    assert load(str(make_wav("a.wav", sine(440, -6, 10))), 5, 99).end == 10


def test_too_large(make_wav, sine, monkeypatch):
    path = make_wav("a.wav", sine(440, -6, 10))
    monkeypatch.setattr(audio, "MAX_VALUES", 48000 * 5)
    with pytest.raises(AudioError, match="shorter start and end"):
        load(str(path))
    assert load(str(path), 0, 4).end == 4


def test_empty_file(make_wav):
    with pytest.raises(AudioError, match="no audio"):
        load(str(make_wav("a.wav", np.zeros(0))))


def test_invalid_samples(make_wav):
    with pytest.raises(AudioError, match="invalid samples"):
        load(str(make_wav("a.wav", np.array([0.0, np.nan]))))


def test_mp3_cut_short(make_wav, sine):
    path = make_wav("a.mp3", sine(440, -6, 20), subtype="MPEG_LAYER_III")
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    for start, end in [(0, None), (15, 18)]:
        with pytest.raises(AudioError, match="ends early"):
            load(str(path), start, end)
    assert load(str(path), 0, 5).end == 5


def test_mp3_without_length(tmp_path):
    # Variable bitrate, quiet then busy, with the frame that stores the length
    # removed: the length guessed from the first bitrate is far too long or short.
    noise = np.random.default_rng(1).normal(0, 0.2, 20 * 48000)
    path = tmp_path / "a.mp3"
    with sf.SoundFile(
        path,
        "w",
        48000,
        1,
        "MPEG_LAYER_III",
        format="MP3",
        bitrate_mode="VARIABLE",
        compression_level=0.5,
    ) as f:
        f.write(np.concatenate([noise, np.zeros(20 * 48000)]))
    whole = path.read_bytes()
    assert load(str(path)).duration == pytest.approx(40, abs=0.1)
    tag = max(whole.find(b"Xing"), whole.find(b"Info"))
    assert tag > 0
    path.write_bytes(whole[whole.index(whole[:2], tag) :])
    with pytest.raises(AudioError, match="doesn't store its length"):
        load(str(path))


def test_mp3_with_extra_data_at_the_end(tmp_path, sine):
    # No stored length, and a trailing tag: the guessed length is 0.1 s too long.
    path = tmp_path / "a.mp3"
    with sf.SoundFile(
        path,
        "w",
        48000,
        1,
        "MPEG_LAYER_III",
        format="MP3",
        bitrate_mode="CONSTANT",
        compression_level=0.0,
    ) as f:
        f.write(sine(440, -6, 10))
    whole = path.read_bytes()
    tag = max(whole.find(b"Xing"), whole.find(b"Info"))
    music = whole[whole.index(whole[:2], tag) :]
    path.write_bytes(music)
    real = load(str(path)).duration
    path.write_bytes(music + b"\0" * (len(music) // 100))
    clip = load(str(path))
    assert clip.duration == clip.end == pytest.approx(real, abs=0.001)
    assert len(clip.data) == round(real * clip.rate)
    with pytest.raises(AudioError, match="ends early"):
        load(str(path), real + 0.05)


@pytest.mark.parametrize("rate", [22050, 44100, 48000])
@pytest.mark.parametrize("tag", ["whole", "no delay", "none"])
def test_mp3_lead_in_is_skipped(tmp_path, rate, tag):
    # RX leaves out the 1105 samples an MP3 encoder and decoder add at the start.
    x = np.zeros(4 * rate)
    x[2 * rate] = 0.9
    path = tmp_path / "a.mp3"
    with sf.SoundFile(
        path,
        "w",
        rate,
        1,
        "MPEG_LAYER_III",
        format="MP3",
        bitrate_mode="CONSTANT",
        compression_level=0.0,
    ) as f:
        f.write(x)
    whole = path.read_bytes()
    at = max(whole.find(b"Xing"), whole.find(b"Info"))
    assert at > 0
    if tag == "no delay":
        path.write_bytes(whole[: at + 141] + bytes(3) + whole[at + 144 :])
    elif tag == "none":
        path.write_bytes(whole[whole.index(whole[:2], at) :])
    clip = load(str(path))
    assert np.abs(clip.data[:, 0]).argmax() == pytest.approx(2 * rate, abs=2)
    assert clip.duration == pytest.approx(len(clip.data) / rate)
    part = load(str(path), 1.5, 2.5)
    assert np.abs(part.data[:, 0]).argmax() == pytest.approx(0.5 * rate, abs=2)


def test_to_db():
    assert to_db(1.0) == 0
    assert to_db(0.1) == pytest.approx(-20)
    assert to_db(0.1, power=True) == pytest.approx(-10)
    assert to_db(0.0) is None
