"""MCP server: measure and convert audio files."""

from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from . import compare as _compare
from . import export as _export
from . import spectrum as _spectrum
from . import statistics as _statistics
from . import stereo as _stereo

server = FastMCP(
    "audio-analyzer",
    instructions=(
        "Measures saved audio files the way the iZotope RX 12 Audio Editor does. "
        "It can't see RX itself: unsaved edits, the current selection and open "
        "module settings are not visible, so ask the user to save or export from "
        "RX first. Times are seconds from the start of the file. A null level "
        "means silence, or a range too short to measure."
    ),
)
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
NEW_FILE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, openWorldHint=False
)


@server.tool(annotations=READ_ONLY)
def waveform_statistics(
    path: str,
    start: float = 0,
    end: float | None = None,
    rms_reference: Literal["aes17", "square"] = "aes17",
) -> dict:
    """Measure the values shown in RX's Waveform Statistics window.

    Per channel: true peak, sample peak, max/min/total RMS, possibly clipped
    samples and DC offset. Overall: momentary, short-term and integrated loudness,
    and loudness range. Loudness agrees with RX within 0.1 LU, loudness
    range within 0.4 and the clipped count within 3%. Reads WAV, AIFF, FLAC or
    MP3, whole or from start to end.
    rms_reference matches RX's "Calculate RMS using AES-17" preference: aes17 when
    it is on, square when it is off.
    """
    return _statistics.waveform_statistics(path, start, end, rms_reference)


@server.tool(annotations=READ_ONLY)
def spectrum(
    path: str,
    start: float = 0,
    end: float | None = None,
    fft_size: int = 4096,
    peaks: int = 10,
) -> dict:
    """Measure the average spectrum, like RX's Spectrum Analyzer on a selection.

    Per channel: the highest level in each 1/3-octave band, and the strongest
    peaks with exact frequency, level and nearest note. A full-scale sine's peak
    reads 0 dB. Bands follow RX's curve, which sits 2.4 dB under a steady tone's
    peak. Peaks less than about a semitone apart count as one. fft_size is a power
    of two from 1024 to 65536; to compare with RX, use the FFT size set there.
    Larger separates neighbouring low notes better, but reads
    short sounds lower. peaks is how many to list, 1 to 100.
    """
    return _spectrum.spectrum(path, start, end, fft_size, peaks)


@server.tool(annotations=READ_ONLY)
def stereo(path: str, start: float = 0, end: float | None = None) -> dict:
    """Measure stereo width, left/right balance and mono loss, overall and in 9 bands.

    balance_db is left minus right: above 0 leans left. side_vs_mid_db is the
    width: 0 means sides as loud as the centre, -20 hardly any width, null with
    correlation 1 fully mono. mono_loss_db is how much quieter the band gets when
    played in mono, compared with the average of the two sides. A full-scale sine
    reads 0 dB. Stereo files only.
    """
    return _stereo.stereo(path, start, end)


@server.tool(annotations=READ_ONLY)
def compare_versions(
    before: str,
    after: str,
    tempo: float | None = None,
    start: float = 0,
    end: float | None = None,
) -> dict:
    """Compare two versions of the same song, such as two mixes.

    Lists loudness, peaks, and the level and stereo width of 9 bands, with what
    changed. offset_seconds is how much later the music starts in after, up to
    5 s; the versions are lined up by it. With the tempo (ask the user, don't
    guess), hits gives the level of the first 80 ms of each sixteenth note,
    averaged over all bars, so a kick or snare change shows on its own steps.
    That assumes 4/4, a constant tempo and a bar beginning at start. Compare
    change_db with the change in integrated_lufs to tell a new balance from a
    louder file.
    """
    return _compare.compare(before, after, tempo, start, end)


@server.tool(annotations=NEW_FILE)
def export_audio(
    path: str,
    format: Literal["wav", "flac", "mp3"],
    name: str | None = None,
    start: float = 0,
    end: float | None = None,
    bit_depth: Literal[16, 24] = 24,
    sample_rate: Literal[44100, 48000] | None = None,
    avoid_clipping: bool = False,
) -> dict:
    """Convert a saved audio file to a new WAV, FLAC or 320 kbps MP3 at best quality.

    Use only when the user asks for an export. The defaults are the best quality:
    leave bit_depth and sample_rate alone unless the user asks for 16-bit or a
    sample rate. Dither is added when 16-bit needs it. The new file goes to
    Music/Audio Analyzer Exports; nothing is overwritten and the source is not changed.
    name is a plain file name and defaults to the source's.
    An MP3 whose peaks would go over 0 dB is made again a little lower. WAV and
    FLAC keep their level: if clipped_samples is above 0, those samples were over
    full scale and were cut, so tell the user and offer avoid_clipping, which lowers
    the whole file just enough. Tell the user when level_change_db isn't 0.
    """
    return _export.export_audio(
        path, format, name, start, end, bit_depth, sample_rate, avoid_clipping
    )


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
