import asyncio
import json
import sys

import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from audio_analyzer import export
from audio_analyzer.server import server

TOOLS = {
    "waveform_statistics",
    "spectrum",
    "stereo",
    "compare_versions",
    "export_audio",
}


def ask(action):
    """Run action(session) against the server through a real MCP client."""

    async def run():
        async with create_connected_server_and_client_session(server) as session:
            return await action(session)

    return asyncio.run(run())


def call(tool, /, **arguments):
    return ask(lambda s: s.call_tool(tool, arguments))


def strict_json(result):
    def refuse(constant):
        raise AssertionError(f"not valid JSON: {constant}")

    return json.loads(result.content[0].text, parse_constant=refuse)


def test_tool_names():
    tools = ask(lambda s: s.list_tools()).tools
    assert {t.name for t in tools} == TOOLS


def test_read_only_hints():
    tools = ask(lambda s: s.list_tools()).tools
    writers = {t.name for t in tools if not t.annotations.readOnlyHint}
    assert writers == {"export_audio"}


def test_statistics(make_wav, sine):
    path = str(make_wav("a.wav", sine(997, -20, 2)))
    result = strict_json(call("waveform_statistics", path=path, start=0.5))
    assert result["start"] == 0.5
    assert result["channels"][0]["total_rms_db"] == pytest.approx(-20, abs=0.1)


def test_spectrum(make_wav, sine):
    path = str(make_wav("a.wav", sine(440, -12, 2)))
    result = strict_json(call("spectrum", path=path, peaks=1))
    assert result["channels"][0]["peaks"][0]["note"] == "A4"


def test_stereo(make_wav, sine):
    tone = sine(440, -12, 2)
    path = str(make_wav("a.wav", np.column_stack([tone, tone / 2])))
    result = strict_json(call("stereo", path=path))
    assert result["overall"]["balance_db"] == pytest.approx(6.02, abs=0.01)


def test_compare_versions(make_wav, sine):
    before = str(make_wav("a.wav", sine(440, -12, 4)))
    after = str(make_wav("b.wav", sine(440, -10, 4)))
    result = strict_json(
        call("compare_versions", before=before, after=after, tempo=120)
    )
    assert result["loudness"]["change"]["integrated_lufs"] == pytest.approx(2, abs=0.05)
    assert len(result["hits"]["steps"]) == 16


def test_export(make_wav, sine, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "EXPORT_DIR", tmp_path / "out")
    path = str(make_wav("a.wav", sine(440, -12, 2)))
    strict_json(call("export_audio", path=path, format="flac", name="Mix"))
    assert (tmp_path / "out" / "Mix.flac").is_file()


def test_export_options(make_wav, sine, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "EXPORT_DIR", tmp_path / "out")
    result = strict_json(
        call(
            "export_audio",
            path=str(make_wav("a.wav", sine(440, 3, 2))),
            format="flac",
            bit_depth=16,
            sample_rate=44100,
            avoid_clipping=True,
        )
    )
    assert (result["bit_depth"], result["sample_rate"]) == (16, 44100)
    assert result["level_change_db"] == pytest.approx(-3, abs=0.05)


@pytest.mark.parametrize("tool", ["waveform_statistics", "spectrum"])
def test_silence_is_valid_json(make_wav, tool):
    path = str(make_wav("a.wav", np.zeros(5 * 48000)))
    strict_json(call(tool, path=path))


def test_error_reaches_claude():
    result = call("waveform_statistics", path="C:/nope.wav")
    assert result.isError
    assert "File not found: C:/nope.wav" in result.content[0].text


def test_runs_as_a_program():
    async def run():
        program = StdioServerParameters(
            command=sys.executable, args=["-m", "audio_analyzer.server"]
        )
        async with stdio_client(program) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                return await session.list_tools()

    assert {t.name for t in asyncio.run(run()).tools} == TOOLS
