# Audio Analyzer

A local MCP server that lets Claude measure and convert audio files. It works on
its own: iZotope RX isn't needed, and it can't see what is open in RX.

## Tools

| Tool | What it does |
|---|---|
| `waveform_statistics` | Peaks, RMS, possibly clipped samples, DC offset and loudness |
| `spectrum` | Average spectrum in 1/3-octave bands, and the strongest peaks |
| `stereo` | Stereo width, left/right balance and mono loss, overall and in 9 bands |
| `compare_versions` | What changed between two mixes: loudness, tone, width and, with the tempo, each hit in the bar |
| `export_audio` | New WAV or FLAC (24 or 16-bit) or 320 kbps MP3 in `Music\Audio Analyzer Exports` |

All take a whole file or a time range in seconds. They read WAV, AIFF, FLAC
and MP3.

## Install

Needs [uv](https://docs.astral.sh/uv/). Register it with Claude Code, then start a
new session:

```powershell
claude mcp add --scope user audio-analyzer -- uv run --directory <this folder> audio-analyzer
```

## Limits

- Loudness compared with RX 12's Waveform Statistics on 15 finished songs: maximum
  momentary, maximum short-term and integrated loudness agree within 0.1 LU, loudness
  range within 0.4 LU. RX's own values are rounded to 0.1.
- On the same songs, peaks, RMS and DC offset agree within 0.03 dB, and possibly clipped
  samples within 3%. RX stops counting at 100,000.
- Spectrum compared with RX's Spectrum Analyzer (whole file selected, FFT size 4096,
  cos³ window, 4x overlap) on 3 finished songs and on test tones and noise: 70 points
  along the songs' curves agree within 0.3 dB, and peaks within 0.1 dB and 0.3 Hz. When
  comparing, set `fft_size` to the FFT size used in RX. Peaks within a semitone are
  listed as one.
- Stereo compared with FFmpeg's `firequalizer` and `astats` filters on 6 finished songs,
  9 bands each: balance and mono loss agree within 0.03 dB, levels and width within
  0.15 dB. It has not been compared with a stereo meter plugin.
- Hits compared with FFmpeg the same way on 3 mixes of one song: 108 changes agree within
  0.2 dB. They need 4/4 at a constant tempo, with a bar beginning at the range's start,
  and cover up to 20 minutes. Versions may start up to 5 s apart.
- The few milliseconds an MP3 encoder adds at the start are left out, as in RX. Times
  count from there, and exports leave them out too.
- Momentary and short-term loudness follow RX, whose windows fade in and out. Meters
  that use the plain EBU windows can show maximums up to about 1.5 LU different.
- Loudness is measured for mono and stereo only.
- WAV and FLAC exports hold the same samples as a 16 or 24-bit source. Going down to 16
  bits adds TPDF dither, with noise at -93.3 dB, the same as FFmpeg's.
- An MP3 whose true peak would go over 0 dB is made again at a lower level. FFmpeg
  measured 5 finished songs at 0.0 dB or below.
- Changing the sample rate keeps everything up to 20 kHz and removes what the new rate
  can't hold by 120 dB.
- Exports don't carry over tags or cover art.
- About 69 minutes of 48 kHz stereo at a time.

## Check

```powershell
bash scripts/verify.sh
```

## License

[GNU General Public License v3.0](LICENSE)
