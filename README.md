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

- Loudness compared with RX 12's Waveform Statistics on 13 finished songs: maximum
  momentary and short-term loudness agree within 0.1 LU, integrated loudness within
  0.2 LU and loudness range within 0.5 LU. RX's own values are rounded to 0.1.
- On the same songs, peaks, RMS and DC offset agree within 0.03 dB or RX's own rounding,
  except maximum RMS on one MP3 (0.2 dB higher): RX leaves out the few milliseconds an
  MP3 encoder adds at the start, this tool doesn't.
- On clipped songs RX counts up to about 20% more possibly clipped samples. Both show
  none on unclipped songs. The spectrum hasn't been compared.
- Momentary and short-term loudness follow RX, whose windows fade in and out. Meters
  that use the plain EBU windows can show maximums up to about 1.5 LU different.
- Loudness is measured for mono and stereo only.
- Exports don't carry over tags or cover art.
- About 69 minutes of 48 kHz stereo at a time.

## Check

```powershell
bash scripts/verify.sh
```
