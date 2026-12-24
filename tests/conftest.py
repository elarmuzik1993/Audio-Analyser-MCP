import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def make_wav(tmp_path):
    """Write samples to a file whose format follows the name's extension."""

    def make(name, data, rate=48000, subtype="FLOAT"):
        path = tmp_path / name
        sf.write(path, data, rate, subtype=subtype)
        return path

    return make


@pytest.fixture
def sine():
    def make(freq, dbfs, seconds, rate=48000, phase=0.0):
        t = np.arange(round(seconds * rate)) / rate
        return 10 ** (dbfs / 20) * np.sin(2 * np.pi * freq * t + phase)

    return make
