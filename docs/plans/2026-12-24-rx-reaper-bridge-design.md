# RX bridge for REAPER: design

Status: first version approved 2026-12-24. Revised the same day at the user's
request (reading first, plus music export); the revision awaits approval.

## Intent

Let Claude read the settings of iZotope RX 12 plugins on REAPER tracks, and
export the user's music from REAPER. Reading matters most.

## Approaches

| Approach | Trade-off |
|---|---|
| **Small bridge of our own (chosen)** | Little code and narrow access, but ours to maintain |
| Install `wretcher207/reaper-daemon` | Quickest, but gives much broader access to REAPER |
| Fork an existing server | Head start, but inherits a lot of unrelated code |

## Architecture

    Claude <-> MCP server (Python, stdio) <-> request/reply files <-> Lua script in REAPER <-> RX plugins, render

## Tools

- `rx_status`: is REAPER running and the script responding?
- `list_rx_plugins`: track, position, bypass state, unique ID, and which is focused.
- `get_rx_parameters`: names, displayed values and raw 0-1 values. Defaults to
  the focused plugin.
- `export_music`: renders the open project's master mix, whole or time
  selection, to a new WAV (24-bit) or MP3 (320 kbps) file.
- `get_export_status`: rendering, done or failed, with the file path and
  REAPER's own statistics for the file.

## Constraints

- Local only, no network port.
- Never changes plugin settings, tracks or audio, and never saves the project.
- Export never overwrites a file. It changes REAPER's render settings only while
  rendering, then restores them.
- Exports go to `%USERPROFILE%\Music\RX Bridge Exports`.
- Plugins are addressed by REAPER's FX GUID, never by position alone.
- REAPER closed or busy gives a clear error. Expired requests are never run.
- No arbitrary scripts, no access to non-RX plugins.
- Windows 11, REAPER 7.86, RX 12 VST3 plugins.

## Non-goals for version 1

- Changing plugin settings (possible later add-on).
- Stems, regions, and render-time normalization, fades or limiting.
- Take FX (plugins on individual clips).
- RX internal data: spectrograms, learned noise profiles, assistant reasoning.
- The standalone RX 12 Audio Editor, including its Waveform Statistics and
  Spectrum Analyzer windows and files open there.

## Gate

Before the bridge is built, a throwaway Lua script lists what RX 12 De-click and
Voice De-noise expose. If the values aren't useful, reading is dropped and the
user decides whether export alone is worth building.

## Success

Claude's readings match the plugin window. An exported file sounds the same as
REAPER's own render, and the user's render settings are unchanged afterwards.

## Left to the builder

File format, polling rate, timeouts and code layout.
