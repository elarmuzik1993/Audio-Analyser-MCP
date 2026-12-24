import numpy as np
import pytest

from audio_analyzer.audio import AudioError
from audio_analyzer.compare import compare

RATE = 48000
TEMPO = 120  # a sixteenth lasts 0.125 s and a bar 2 s


def beat(kick_db=-12, snare_db=-18, bars=8, rate=RATE):
    """Kick on step 1, snare on step 9, over quiet noise."""
    rng = np.random.default_rng(1)
    count = int(0.08 * rate)
    t = np.arange(count) / rate
    fade = np.hanning(count)
    kick = 10 ** (kick_db / 20) * np.sin(2 * np.pi * 85 * t) * fade
    snare = 10 ** (snare_db / 20) * np.sin(2 * np.pi * 3000 * t) * fade
    song = rng.normal(0, 0.0003, bars * 2 * rate)
    for bar in range(bars):
        for step, sound in ((0, kick), (8, snare)):
            at = int((bar * 2 + step * 0.125) * rate)
            song[at : at + count] += sound
    return song


@pytest.fixture
def run(make_wav):
    def call(before, after, rates=(RATE, RATE), **options):
        a = make_wav("before.wav", before, rates[0])
        b = make_wav("after.wav", after, rates[1])
        return compare(str(a), str(b), **options)

    return call


def step(result, number, low):
    index = [b["low_hz"] for b in result["hits"]["bands"]].index(low)
    found = result["hits"]["steps"][number - 1]
    assert found["step"] == number
    return found["change_db"][index]


def test_same_file_has_no_changes(run):
    result = run(beat(), beat(), tempo=TEMPO)
    assert result["offset_seconds"] == 0
    assert set(result["loudness"]["change"].values()) == {0}
    assert {b["change_db"] for b in result["bands"]} == {0}
    changes = [c for s in result["hits"]["steps"] for c in s["change_db"]]
    assert set(changes) == {0}


def test_louder_file(run):
    result = run(beat(), beat() * 10 ** (2 / 20))
    assert result["loudness"]["change"]["integrated_lufs"] == pytest.approx(2, abs=0.05)
    for b in result["bands"]:
        assert b["change_db"] == pytest.approx(2, abs=0.05)


def test_louder_kick_shows_on_its_step_and_band(run):
    result = run(beat(kick_db=-12), beat(kick_db=-9), tempo=TEMPO)
    assert step(result, 1, 60) == pytest.approx(3, abs=0.1)
    assert step(result, 9, 2000) == pytest.approx(0, abs=0.1)
    assert step(result, 5, 2000) == pytest.approx(0, abs=0.1)


def test_softer_snare(run):
    result = run(beat(snare_db=-18), beat(snare_db=-20), tempo=TEMPO)
    assert step(result, 9, 2000) == pytest.approx(-2, abs=0.1)
    assert step(result, 1, 60) == pytest.approx(0, abs=0.1)


@pytest.mark.parametrize("seconds", [0.3, -0.3])
def test_shifted_file_is_lined_up(run, seconds):
    song, pad = beat(), np.zeros(int(0.3 * RATE))
    late = np.concatenate([pad, beat(kick_db=-9)])
    early = beat(kick_db=-9)[len(pad) :]
    result = run(song, late if seconds > 0 else early, tempo=TEMPO)
    assert result["offset_seconds"] == pytest.approx(seconds, abs=0.001)
    assert step(result, 1, 60) == pytest.approx(3, abs=0.2)


def test_different_sample_rates(run):
    result = run(beat(), beat(rate=44100), rates=(RATE, 44100), tempo=TEMPO)
    assert result["offset_seconds"] == pytest.approx(0, abs=0.001)
    assert step(result, 1, 60) == pytest.approx(0, abs=0.1)


def test_grid_starts_at_start(run):
    # From 1 s, the snare that was on step 9 is on step 1.
    result = run(beat(), beat(snare_db=-15), tempo=TEMPO, start=1)
    assert step(result, 1, 2000) == pytest.approx(3, abs=0.1)


def test_no_tempo_no_hits(run):
    assert run(beat(), beat())["hits"] is None


def test_stereo_change(run):
    song = beat()
    side = np.random.default_rng(2).normal(0, 0.01, len(song))
    narrow = np.column_stack([song, song])
    wide = np.column_stack([song + side, song - side])
    bands = run(narrow, wide)["bands"]
    assert bands[-1]["before"]["side_vs_mid_db"] is None
    assert bands[-1]["after"]["side_vs_mid_db"] > 0


def test_mono_files_have_no_stereo_values(run):
    assert run(beat(), beat())["bands"][0]["before"] is None


def test_silence(run):
    quiet = np.zeros(4 * RATE)
    result = run(quiet, quiet, tempo=TEMPO)
    assert {b["change_db"] for b in result["bands"]} == {None}


@pytest.mark.parametrize("tempo", [0, 20, 500, float("nan")])
def test_bad_tempo(run, tempo):
    with pytest.raises(AudioError, match="tempo"):
        run(beat(), beat(), tempo=tempo)


def test_range_shorter_than_a_bar(run):
    with pytest.raises(AudioError, match="one bar"):
        run(beat(), beat(), tempo=TEMPO, end=1.5)


@pytest.mark.parametrize("start", [0, 2])
def test_loud_bass_does_not_hide_a_change_in_the_next_band(run, sine, start):
    # Faded, since a sudden start is a click. A range must not add one either.
    t = np.arange(16 * RATE) / RATE
    bass = sine(50, -12, 16) * np.minimum(1, np.minimum(t, 16 - t) / 1.5)
    before = bass + beat(kick_db=-36)
    after = bass + beat(kick_db=-33)
    result = run(before, after, tempo=TEMPO, start=start)
    assert step(result, 1, 60) == pytest.approx(3, abs=0.3)
