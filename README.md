# RX Editor MCP

A local MCP server that lets Claude measure and export audio files you work on in
the iZotope RX 12 Audio Editor.

## Tools

| Tool | What it does |
|---|---|
| `waveform_statistics` | Peaks, RMS, possibly clipped samples, DC offset and loudness |
| `spectrum` | Average spectrum in 1/3-octave bands, and the strongest peaks |
| `export_audio` | New 24-bit WAV, 24-bit FLAC or 320 kbps MP3 in `Music\RX MCP Exports` |

All three take a whole file or a time range in seconds. Reading RX's history and
marker exports is planned but not built yet.

## Install

Needs [uv](https://docs.astral.sh/uv/). Register it with Claude Code, then start a
new session:

```powershell
claude mcp add --scope user rx-editor -- uv run --directory <this folder> rx-editor-mcp
```

## Limits

- It reads files, not RX. Save or export your work from RX first; unsaved edits,
  the current selection and open module settings aren't visible.
- `.rxdoc` files can only be opened in RX.
- The numbers follow the definitions in the RX 12 manual but haven't been compared
  with RX's own windows yet.
- Loudness is measured for mono and stereo only.
- Exports don't carry over tags or cover art.
- About 69 minutes of 48 kHz stereo at a time.

## Check

```powershell
bash scripts/verify.sh
```
