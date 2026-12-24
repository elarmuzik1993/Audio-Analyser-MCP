import numpy as np
import pytest

from audio_analyzer.audio import AudioError
from audio_analyzer.spectrum import spectrum


@pytest.fixture
def measure(make_wav):
    def run(data, rate=48000, **options):
        return spectrum(str(make_wav("a.wav", data, rate)), **options)

    return run


def close(peak, hz, db):
    return abs(peak["hz"] - hz) < 0.5 and abs(peak["db"] - db) < 0.3


def test_peak_exact(measure, sine):
    peak = measure(sine(440, -12, 5))["channels"][0]["peaks"][0]
    assert close(peak, 440, -12)
    assert peak["note"] == "A4"


def test_peak_between_bins(measure, sine):
    assert close(measure(sine(1001.3, -12, 5))["channels"][0]["peaks"][0], 1001.3, -12)


def test_pure_tone_has_one_peak(measure, sine):
    # Window side lobes must not be reported as peaks.
    assert len(measure(sine(1001.3, -12, 5))["channels"][0]["peaks"]) == 1


def test_two_tones(measure, sine):
    peaks = measure(sine(1000, -10, 5) + sine(50, -40, 5))["channels"][0]["peaks"]
    assert len(peaks) == 2
    assert close(peaks[0], 1000, -10)
    assert close(peaks[1], 50, -40)


def test_peak_limit(measure):
    noise = np.random.default_rng(1).normal(0, 0.1, 48000)
    assert len(measure(noise, peaks=3)["channels"][0]["peaks"]) == 3


def test_note_with_cents(measure, sine):
    peak = measure(sine(445, -12, 5))["channels"][0]["peaks"][0]
    assert peak["note"] == "A4 +20c"


def test_bands(measure, sine):
    bands = measure(sine(1000, -12, 5))["channels"][0]["bands"]
    assert bands[0]["hz"] == pytest.approx(20, abs=0.5)
    assert bands[-1]["hz"] <= 24000
    loudest = max((b for b in bands if b["db"] is not None), key=lambda b: b["db"])
    assert loudest["hz"] == pytest.approx(1000)
    # As in RX, the curve sits 2.4 dB under a steady tone, whose power is spread
    # over a few bins, and up to 1 dB lower if the tone falls between two bins.
    assert -15.5 < loudest["db"] < -14.3


def test_channels_separate(measure, sine):
    x = np.column_stack([sine(440, -12, 2), sine(880, -20, 2)])
    left, right = measure(x)["channels"]
    assert close(left["peaks"][0], 440, -12)
    assert close(right["peaks"][0], 880, -20)


def test_short_clip(measure, sine):
    assert measure(sine(440, -12, 4096 / 48000))["fft_size"] == 4096


def test_too_short(measure, sine):
    with pytest.raises(AudioError, match="too short"):
        measure(sine(440, -12, 0.02))


@pytest.mark.parametrize("size", [1000, 512, 131072])
def test_bad_fft_size(measure, sine, size):
    with pytest.raises(AudioError, match="power of two from 1024 to 65536"):
        measure(sine(440, -12, 1), fft_size=size)


def test_silence(measure):
    channel = measure(np.zeros(48000))["channels"][0]
    assert channel["peaks"] == []
    assert {b["db"] for b in channel["bands"]} == {None}


def notes(result):
    return [p["note"].split()[0] for p in result["channels"][0]["peaks"]]


@pytest.mark.parametrize("fft_size", [16384, 65536])
def test_vibrato_is_one_peak_per_note(measure, sine, fft_size):
    t = np.arange(10 * 48000) / 48000
    vibrato = 440 * 2 ** (0.5 / 12 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(vibrato) / 48000
    x = sum(0.2 / k * np.sin(k * phase) for k in (1, 2, 3)) + sine(660, -30, 10)
    found = notes(measure(x, fft_size=fft_size))
    assert sorted(found[:4]) == ["A4", "A5", "E5", "E6"]


def test_decaying_note_has_no_noise_peaks(measure, sine):
    x = sine(440, -6, 5) * np.exp(-np.arange(5 * 48000) / 48000)
    x += np.random.default_rng(1).normal(0, 1e-5, len(x))
    assert notes(measure(x)) == ["A4"]


def test_chord_keeps_neighbouring_notes(measure, sine):
    x = sum(sine(f, -20, 5) for f in (440, 466.16, 493.88))
    assert sorted(notes(measure(x, fft_size=16384))) == ["A#4", "A4", "B4"]


def test_strongest_peak_survives_a_limit_of_one(measure, sine):
    # The louder tone sits between two bins, so its top bin is the lower one.
    bin_hz = 48000 / 16384
    x = sine(100 * bin_hz, -12, 5) + sine(300.5 * bin_hz, -11.1, 5)
    peak = measure(x, fft_size=16384, peaks=1)["channels"][0]["peaks"][0]
    assert close(peak, 300.5 * bin_hz, -11.1)


@pytest.mark.parametrize("peaks", [0, -1, 101])
def test_bad_peaks(measure, sine, peaks):
    with pytest.raises(AudioError, match="peaks must be from 1 to 100"):
        measure(sine(440, -12, 1), peaks=peaks)


def test_end_of_range_counts(measure, sine):
    x = np.concatenate([np.zeros(17000), sine(1000, -6, 7000 / 48000)])
    assert notes(measure(x))[0] == "B5"


def test_average_covers_range(measure, sine):
    # Half tone, half silence: RX averages levels, not power, so 6 dB lower.
    x = np.concatenate([sine(1000, -12, 10), np.zeros(480000)])
    assert close(measure(x)["channels"][0]["peaks"][0], 1000, -18)
    assert close(measure(x, end=9)["channels"][0]["peaks"][0], 1000, -12)


def test_default_fft_size(measure, sine):
    assert measure(sine(440, -12, 1))["fft_size"] == 4096


def test_noise_level_as_in_rx(measure):
    # RX read -50.9 dB on this kind of noise at 1 kHz; bands hold the highest bin.
    noise = np.random.default_rng(1).normal(0, 0.1, 20 * 44100)
    bands = measure(noise, rate=44100)["channels"][0]["bands"]
    levels = [b["db"] for b in bands if 100 < b["hz"] < 1000]
    assert np.mean(levels) == pytest.approx(-50.9, abs=0.3)


def test_close_tones_keep_their_own_levels(measure, sine):
    # Six bins apart: a peak's level must stop at the dip before its neighbour.
    x = sine(1000, -20, 5) + sine(1000 + 6 * 48000 / 4096, -20, 5)
    peaks = measure(x)["channels"][0]["peaks"]
    assert [round(p["db"], 1) for p in peaks] == [-20, -20]


def test_semitone_apart_stays_two_notes(measure, sine):
    # Both round towards each other in whole bins, which must not merge them.
    x = sine(878.4, -20, 5, 44100) + sine(929.8, -23, 5, 44100)
    assert notes(measure(x, rate=44100)) == ["A5", "A#5"]
