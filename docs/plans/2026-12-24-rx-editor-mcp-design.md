# RX Audio Editor MCP server: design

Status: approach approved 2026-12-24; this document awaits approval.

## Intent

Let Claude read what the user sees in the RX 12 Audio Editor, mainly Waveform
Statistics and Spectrum Analyzer, and export finished music to other formats.

## Approaches

| Approach | Trade-off |
|---|---|
| **Work from files (chosen)** | Repeatable numbers and no link to RX needed, but only sees saved or exported work |
| Screenshots of RX | RX's own numbers, but slow, needs the window open, and curves are approximate |
| REAPER bridge | Exact plugin settings, but can't see the RX Audio Editor |

The RX 12 manual documents no scripting or command-line control of the editor.

## Architecture

    RX 12 -> saved audio, history XML, marker file -> MCP server (Python, stdio, local) <-> Claude

## Tools

- `waveform_statistics`: the values in RX's window, for the whole file or a time
  range: true peak, sample peak, max/min/total RMS, possibly clipped samples, DC
  offset, max momentary and short-term loudness, integrated loudness, loudness range.
- `spectrum`: average spectrum per channel, plus the strongest peaks with
  frequency, level and nearest note.
- `read_history`: edits from RX's **File > Export History as XML**.
- `read_markers`: markers and regions from RX's **Export Marker File**.
- `export_audio`: converts a saved file, whole or a time range, to a new 24-bit
  WAV, 24-bit FLAC or 320 kbps MP3.

## Measurement rules (from the RX 12 manual, pages 72 and 232-234)

- RMS: Hann window with a 100 ms period. Reference is AES-17 (full-scale sine =
  0 dB) or full-scale square = 0 dB, 3 dB apart, matching RX's preference.
- Momentary 400 ms, short-term 3000 ms, integrated per BS.1770-2.
- Possibly clipped: samples where the true peak exceeds 0 dBTP.
- DC offset in percent of full scale.
- Statistics always cover all frequencies, as in RX.

## Constraints

- Local only, no network port. Source files are never changed.
- Exports go to `%USERPROFILE%\Music\RX MCP Exports` and never overwrite a file.
- Reads WAV, AIFF, FLAC and MP3. `.rxdoc` gives an error saying to export first.
- Windows 11, Python 3.13.

## Non-goals for version 1

- Unsaved RX edits, the current selection, and module settings not yet applied.
- Controlling RX, repairing audio, spectrogram images, normalization, metadata tags.

## Success

Against RX's own window on three of the user's files: levels and loudness within
0.1 dB, true peak within 0.3 dB, spectrum peaks within 1 Hz and 1 dB. Any value
that can't meet this is reported as approximate, or removed.

## Open risk

The layouts of the history XML and marker file aren't documented, so those two
tools are built from files the user exports.
