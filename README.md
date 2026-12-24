# Audio Analyzer

A local MCP server that lets Claude measure and convert audio files. It works on
its own: iZotope RX isn't needed, and it can't see what is open in RX.

## Tools

| Tool | What it does |
|---|---|
| `waveform_statistics` | Peaks, RMS, possibly clipped samples, DC offset and loudness |
| `spectrum` | Average spectrum in 1/3-octave bands, and the strongest peaks |
| `export_audio` | New 24-bit WAV, 24-bit FLAC or 320 kbps MP3 in `Music\Audio Analyzer Exports` |

All three take a whole file or a time range in seconds. They read WAV, AIFF, FLAC
and MP3.

## Install

Needs [uv](https://docs.astral.sh/uv/). Register it with Claude Code, then start a
new session:

```powershell
claude mcp add --scope user audio-analyzer -- uv run --directory <this folder> audio-analyzer
```

## Limits

- The measurements follow the definitions in the RX 12 manual, but haven't been
  compared with RX's own windows.
- Loudness is measured for mono and stereo only.
- Exports don't carry over tags or cover art.
- About 69 minutes of 48 kHz stereo at a time.

## Check

```powershell
bash scripts/verify.sh
```
