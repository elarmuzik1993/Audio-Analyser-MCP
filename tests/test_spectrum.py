import numpy as np
import pytest

from rx_editor_mcp.audio import RxError
from rx_editor_mcp.spectrum import spectrum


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
    # A tone between two bins reads up to 1.5 dB low in a single bin.
    assert -13.5 < loudest["db"] <= -12


def test_channels_separate(measure, sine):
    x = np.column_stack([sine(440, -12, 2), sine(880, -20, 2)])
    left, right = measure(x)["channels"]
    assert close(left["peaks"][0], 440, -12)
    assert close(right["peaks"][0], 880, -20)


def test_short_clip(measure, sine):
    assert measure(sine(440, -12, 4096 / 48000))["fft_size"] == 4096


def test_too_short(measure, sine):
    with pytest.raises(RxError, match="too short"):
        measure(sine(440, -12, 0.02))


@pytest.mark.parametrize("size", [1000, 512, 131072])
def test_bad_fft_size(measure, sine, size):
    with pytest.raises(RxError, match="power of two from 1024 to 65536"):
        measure(sine(440, -12, 1), fft_size=size)


def test_silence(measure):
    channel = measure(np.zeros(48000))["channels"][0]
    assert channel["peaks"] == []
    assert {b["db"] for b in channel["bands"]} == {None}


def test_average_covers_range(measure, sine):
    # Half tone, half silence: average power is halved, so 3 dB lower.
    x = np.concatenate([sine(1000, -12, 10), np.zeros(480000)])
    assert close(measure(x)["channels"][0]["peaks"][0], 1000, -15)
    assert close(measure(x, end=9)["channels"][0]["peaks"][0], 1000, -12)
