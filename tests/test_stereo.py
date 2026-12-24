import numpy as np
import pytest

from audio_analyzer.audio import AudioError
from audio_analyzer.stereo import stereo


@pytest.fixture
def measure(make_wav):
    def run(left, right, rate=48000, **options):
        data = np.column_stack([left, right])
        return stereo(str(make_wav("a.wav", data, rate)), **options)

    return run


def noise(seed, seconds=4, rate=48000):
    return np.random.default_rng(seed).normal(0, 0.05, int(seconds * rate))


def band(result, low):
    return next(b for b in result["bands"] if b["low_hz"] == low)


def test_mono_has_no_side(measure):
    result = measure(noise(1), noise(1))
    for part in [result["overall"], *result["bands"]]:
        assert part["side_vs_mid_db"] is None
        assert part["correlation"] == 1
        assert part["balance_db"] == 0
        assert part["mono_loss_db"] == 0


def test_left_3_db_louder(measure):
    result = measure(noise(1) * 10 ** (3 / 20), noise(1))
    for part in [result["overall"], *result["bands"]]:
        assert part["balance_db"] == pytest.approx(3, abs=0.01)
        assert part["correlation"] == pytest.approx(1, abs=0.001)


def test_unrelated_sides(measure):
    overall = measure(noise(1, 20), noise(2, 20))["overall"]
    assert overall["correlation"] == pytest.approx(0, abs=0.01)
    assert overall["side_vs_mid_db"] == pytest.approx(0, abs=0.1)
    assert overall["mono_loss_db"] == pytest.approx(3.01, abs=0.1)


def test_opposite_sides_vanish_in_mono(measure):
    overall = measure(noise(1), -noise(1))["overall"]
    assert overall["correlation"] == -1
    assert overall["mono_loss_db"] is None
    assert overall["side_vs_mid_db"] is None


def test_known_width(measure):
    # Side 10 dB under mid, from two unrelated signals of known level.
    mid, side = noise(1, 20), noise(2, 20) * 10 ** (-10 / 20)
    overall = measure(mid + side, mid - side)["overall"]
    assert overall["side_vs_mid_db"] == pytest.approx(-10, abs=0.1)


def test_each_band_is_measured_alone(measure, sine):
    low, high = sine(80, -20, 4), sine(5000, -30, 4)
    result = measure(low + high, low - high)
    assert band(result, 60)["correlation"] == pytest.approx(1, abs=0.001)
    assert band(result, 4000)["correlation"] == pytest.approx(-1, abs=0.001)
    assert band(result, 60)["left_db"] == pytest.approx(-20, abs=0.05)
    assert band(result, 4000)["right_db"] == pytest.approx(-30, abs=0.05)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_levels_at_every_rate(measure, sine, rate):
    result = measure(sine(1500, -20, 2, rate), sine(1500, -26, 2, rate), rate)
    assert band(result, 1000)["left_db"] == pytest.approx(-20, abs=0.05)
    assert band(result, 1000)["right_db"] == pytest.approx(-26, abs=0.05)


def test_every_part_of_the_range_counts_equally(measure):
    # A burst at the very end must weigh as much as one in the middle.
    burst, quiet = noise(1, 0.05), np.zeros(48000)
    end = np.concatenate([quiet, burst])
    middle = np.concatenate([quiet[:24000], burst, quiet[24000:]])
    a, b = measure(end, end), measure(middle, middle)
    assert band(a, 2000)["left_db"] == pytest.approx(band(b, 2000)["left_db"], abs=0.1)


def test_one_silent_side(measure):
    overall = measure(noise(1), np.zeros(4 * 48000))["overall"]
    assert overall["right_db"] is None
    assert overall["balance_db"] is None
    assert overall["correlation"] is None
    assert overall["mono_loss_db"] == pytest.approx(3.01, abs=0.01)


def test_silence(measure):
    result = measure(np.zeros(48000), np.zeros(48000))
    for part in [result["overall"], *result["bands"]]:
        values = {k: v for k, v in part.items() if not k.endswith("_hz")}
        assert set(values.values()) == {None}


def test_bands_stop_at_the_file_s_top_frequency(measure):
    bands = measure(noise(1, 2, 16000), noise(1, 2, 16000), 16000)["bands"]
    assert bands[-1]["high_hz"] == 8000


def test_time_range(measure):
    left = np.concatenate([noise(1), noise(1)])
    right = np.concatenate([noise(1), -noise(1)])
    assert measure(left, right, end=4)["overall"]["correlation"] == 1
    assert measure(left, right, start=4)["overall"]["correlation"] == -1


def test_mono_file(make_wav):
    with pytest.raises(AudioError, match="one channel"):
        stereo(str(make_wav("a.wav", noise(1))))


def test_too_short(measure):
    with pytest.raises(AudioError, match="too short"):
        measure(noise(1)[:500], noise(1)[:500])
