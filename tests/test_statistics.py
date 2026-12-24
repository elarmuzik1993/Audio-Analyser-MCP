import numpy as np
import pytest

from audio_analyzer import statistics
from audio_analyzer.audio import AudioError
from audio_analyzer.statistics import waveform_statistics

LEVELS = [
    "true_peak_db",
    "sample_peak_db",
    "max_rms_db",
    "min_rms_db",
    "total_rms_db",
]
LOUDNESS = [
    "max_momentary_lufs",
    "max_short_term_lufs",
    "integrated_lufs",
    "loudness_range_lu",
]


def near(x, tolerance=0.1):
    return pytest.approx(x, abs=tolerance)


def stereo(x):
    return np.column_stack([x, x])


@pytest.fixture
def measure(make_wav):
    def run(data, rate=48000, **options):
        return waveform_statistics(str(make_wav("a.wav", data, rate)), **options)

    return run


def test_sine_levels(measure, sine):
    x = sine(997, -20, 5)
    aes = measure(x)["channels"][0]
    square = measure(x, rms_reference="square")["channels"][0]
    assert aes["sample_peak_db"] == near(-20)
    assert aes["total_rms_db"] == near(-20)
    assert square["total_rms_db"] == near(-23.01)


def test_max_min_rms(measure, sine):
    x = np.concatenate([sine(997, -10, 5), sine(997, -30, 5)])
    c = measure(x)["channels"][0]
    assert (c["max_rms_db"], c["min_rms_db"]) == (near(-10), near(-30))


def test_true_peak_between_samples(measure, sine):
    c = measure(sine(12000, 0, 1, phase=np.pi / 4))["channels"][0]
    assert c["sample_peak_db"] == near(-3.01)
    assert c["true_peak_db"] == near(0, 0.3)


def quarter_rate_tone(level, before_peak):
    """12 kHz at 48 kHz, 10000 samples plus fades; every sample lies the given
    part of a sample away from the nearest peak."""
    fade = np.linspace(0, 1, 480)
    level = level * np.concatenate([fade, np.ones(10000), fade[::-1]])
    x = level * np.cos(np.pi / 2 * (np.arange(len(level)) - before_peak))
    return np.pad(x, 4800)


def slow_ramp():
    edge = np.sin(np.linspace(0, np.pi / 2, 4800)) ** 2
    x = [0.98 * edge, np.linspace(0.98, 1.02, 40001), 1.02 * edge[::-1]]
    return np.pad(np.concatenate(x), 4800)


def separate_samples():
    x = np.zeros(48000)
    x[1000:41000:400] = 1.2
    return x


# The counts RX 12 shows for the same signals.
@pytest.mark.parametrize(
    "signal, count",
    [
        (1.5 * np.sin(2 * np.pi * 997 * np.arange(48000) / 48000), 27474),
        (slow_ramp(), 22031),
        (-slow_ramp(), 22031),
        (separate_samples(), 100),
        (quarter_rate_tone(1.2, 1 / 2), 10164),
        (quarter_rate_tone(1.04, 1 / 4), 5022),
        (quarter_rate_tone(1.015, 1 / 8), 5008),
        (0.5 * np.sin(2 * np.pi * 997 * np.arange(48000) / 48000), 0),
    ],
)
def test_clipped_count_matches_rx(measure, signal, count):
    result = measure(signal)["channels"][0]["possibly_clipped_samples"]
    assert result == pytest.approx(count, rel=0.01)


def test_dc_offset(measure, sine):
    c = measure(sine(997, -20, 5) + 0.01)["channels"][0]
    assert c["dc_offset_percent"] == near(1.0, 0.01)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_loudness_reference(measure, sine, rate):
    result = measure(stereo(sine(1000, -23, 20, rate)), rate)["loudness"]
    assert result["integrated_lufs"] == near(-23)
    assert result["max_momentary_lufs"] == near(-23)
    assert result["max_short_term_lufs"] == near(-23)


# What RX 12 shows for a 1 kHz burst (-6 dBFS, both channels) centred in 20 s of
# silence: burst length, maximum momentary and maximum short-term loudness.
@pytest.mark.parametrize(
    "seconds, momentary, short_term",
    [
        (0.01, -20.8, -29.0),
        (0.1, -10.8, -19.0),
        (0.2, -7.8, -16.0),
        (0.3, -6.3, -14.3),
        (0.4, -6.0, -13.0),
        (1.5, -6.0, -7.4),
        (3.0, -6.0, -6.0),
    ],
)
def test_loudness_of_bursts_matches_rx(measure, seconds, momentary, short_term):
    x = np.zeros(20 * 48000)
    first = round((10 - seconds / 2) * 48000)
    t = np.arange(round(seconds * 48000)) / 48000
    x[first : first + len(t)] = 0.5 * np.sin(2 * np.pi * 1000 * t)
    result = measure(stereo(x))["loudness"]
    # The accuracy the README states, of which 0.05 is RX's own rounding.
    assert result["max_momentary_lufs"] == near(momentary, 0.1)
    assert result["max_short_term_lufs"] == near(short_term, 0.07)


def test_loudness_weighting_reduces_bass(measure, sine):
    # BS.1770's high-pass stage: 40 Hz reads several dB quieter than 1 kHz.
    bass = measure(stereo(sine(40, -23, 10)))["loudness"]["integrated_lufs"]
    assert -31 < bass < -27


def test_gating(measure, sine):
    x = np.concatenate([sine(1000, -23, 20), np.zeros(20 * 48000)])
    assert measure(stereo(x))["loudness"]["integrated_lufs"] == near(-23)


def test_loudness_range(measure, sine):
    x = np.concatenate([sine(1000, -20, 20), sine(1000, -30, 20)])
    assert measure(stereo(x))["loudness"]["loudness_range_lu"] == near(10, 1)


def test_silence(measure):
    result = measure(np.zeros(5 * 48000))
    c = result["channels"][0]
    assert [c[k] for k in LEVELS] == [None] * 5
    assert c["possibly_clipped_samples"] == 0
    assert c["dc_offset_percent"] == 0
    assert [result["loudness"][k] for k in LOUDNESS] == [None] * 4


def test_silent_passage_has_no_minimum(measure, sine):
    x = np.concatenate([sine(997, -10, 2), np.zeros(2 * 48000)])
    assert measure(x)["channels"][0]["min_rms_db"] is None


def test_too_short(measure, sine):
    result = measure(sine(997, -20, 0.2))
    assert result["channels"][0]["sample_peak_db"] == near(-20)
    assert [result["loudness"][k] for k in LOUDNESS] == [None] * 4


def test_shorter_than_rms_window(measure, sine):
    c = measure(sine(997, -20, 0.05))["channels"][0]
    assert (c["max_rms_db"], c["min_rms_db"]) == (None, None)
    assert c["total_rms_db"] == near(-20)


def test_channels_separate(measure, sine):
    x = np.column_stack([sine(997, -10, 2), sine(997, -20, 2)])
    left, right = measure(x)["channels"]
    assert (left["total_rms_db"], right["total_rms_db"]) == (near(-10), near(-20))


def test_more_than_two_channels(measure, sine):
    x = np.column_stack([sine(997, -20, 5)] * 6)
    result = measure(x)
    assert len(result["channels"]) == 6
    assert result["loudness"]["integrated_lufs"] is None
    assert "channel layout" in result["loudness"]["note"]


def test_range(measure, sine):
    x = np.concatenate([sine(997, -10, 5), sine(997, -30, 5)])
    result = measure(x, start=6, end=9)
    assert (result["start"], result["end"], result["duration"]) == (6, 9, 3)
    assert result["channels"][0]["total_rms_db"] == near(-30)


@pytest.mark.parametrize(
    "freq, start, end",
    [(100, 1.001, 2), (100, 1.0025, 2), (40, 1.006, 2.006), (1000, 1.00025, 2.00025)],
)
def test_range_cut_mid_wave_does_not_clip(measure, freq, start, end):
    x = 0.95 * np.sin(2 * np.pi * freq * np.arange(3 * 48000) / 48000)
    c = measure(x, start=start, end=end)["channels"][0]
    assert c["true_peak_db"] == near(20 * np.log10(0.95), 0.05)
    assert c["possibly_clipped_samples"] == 0


def test_range_ignores_clipping_outside_it(measure, sine):
    x = np.concatenate([1.5 * sine(997, 0, 1), sine(997, -20, 1)])
    c = measure(x, start=1.01)["channels"][0]
    assert c["true_peak_db"] == near(-20)
    assert c["possibly_clipped_samples"] == 0


def test_bad_reference(measure, sine):
    with pytest.raises(AudioError, match="aes17 or square"):
        measure(sine(997, -20, 1), rms_reference="x")


def test_blocks_do_not_change_results(measure, monkeypatch):
    x = np.random.default_rng(1).normal(0, 0.3, (5 * 48000, 2))
    whole = measure(x)
    monkeypatch.setattr(statistics, "BLOCK", 10_000)
    small = measure(x)
    for a, b in zip(whole["channels"], small["channels"]):
        assert a == pytest.approx(b, abs=1e-6)
    assert whole["loudness"] == pytest.approx(small["loudness"], abs=1e-6)
