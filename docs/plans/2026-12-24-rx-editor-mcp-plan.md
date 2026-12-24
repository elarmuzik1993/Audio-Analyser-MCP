# RX Audio Editor MCP Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local MCP server that measures, reads and exports files from the RX 12 Audio Editor.

**Architecture:** Plain Python functions, one module per job, each taking a path and returning a dict. A thin FastMCP server exposes five of them as tools. Nothing connects to RX itself.

**Tech Stack:** Python 3.13 via uv, `mcp>=1.9,<2`, `numpy>=2`, `scipy>=1.14`, `soundfile>=0.13`, `defusedxml>=0.7`, `pytest>=8`.

**Spec:** `docs/plans/2026-12-24-rx-editor-mcp-design.md`

## Global Constraints

- Local only, no network port. Source files are never changed.
- Exports go to `%USERPROFILE%\Music\RX MCP Exports` and never overwrite a file.
- Levels in dB; silence is `null`, never `-inf` or `NaN`.
- Times are seconds from the start of the file. `end=None` means the end of the file.
- User-facing problems raise `RxError(message)`.
- Branch `feat/rx-editor-mcp`. Show `git diff` before each commit. No AI attribution. Do not push.

## Review Focus

- Silent or near-silent audio: `null` values, no crash (Tasks 2 and 3).
- A range outside the file, reversed, or too short to measure: clear error or `null` (Tasks 1 to 3).
- Very long files: a clear size error rather than running out of memory (Task 1).
- Float audio above 0 dBFS: measured correctly, and clipping on export is reported (Tasks 2 and 4).
- Accented file names and sample rates other than 48 kHz (Tasks 1, 2 and 4).

## Files

| File | Responsibility |
|---|---|
| `src/rx_editor_mcp/audio.py` | Load audio, check ranges, `RxError`, `to_db` |
| `src/rx_editor_mcp/statistics.py` | Waveform statistics |
| `src/rx_editor_mcp/spectrum.py` | Spectrum and peaks |
| `src/rx_editor_mcp/export.py` | Format conversion |
| `src/rx_editor_mcp/rx_files.py` | History XML and marker files |
| `src/rx_editor_mcp/server.py` | The five MCP tools |
| `tests/conftest.py` | `make_wav(name, data, rate=48000, subtype="FLOAT") -> Path`, `sine(freq, dbfs, seconds, rate=48000)` |
| `tests/test_<module>.py`, `tests/fixtures/` | Tests, and the user's RX samples |
| `scripts/verify.sh` | `uv run pytest -q` |

---

### Task 1: Load audio

**Files:** Create `pyproject.toml`, `.python-version` (3.13), `.gitignore`, `scripts/verify.sh`, `src/rx_editor_mcp/__init__.py`, `audio.py`, `tests/conftest.py`, `tests/test_audio.py`

**Produces:**
- `class RxError(Exception)`
- `@dataclass Clip: data: np.ndarray` (float32, shape `[frames, channels]`), `rate: int`, `start: float`, `end: float`, `duration: float` (of the whole file)
- `load(path: str, start: float = 0, end: float | None = None) -> Clip`, reading only the requested range
- `to_db(x: float, power: bool = False) -> float | None`

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_load_range` | 10 s file, 2 to 5: 3 s of frames, `duration` 10 |
| `test_formats` | WAV, AIFF, FLAC and MP3 load |
| `test_accented_name` | `Été "mix".wav` equivalent without quotes loads |
| `test_float_above_full_scale` | a 1.5 sample stays 1.5 |
| `test_rxdoc` | `RX documents can only be opened in RX. Export the file as WAV first.` |
| `test_missing`, `test_not_audio` | `File not found: <path>`; `Can't read this as audio: <path>` |
| `test_bad_range` | reversed, negative, or starting past the end: error states the file's length |
| `test_end_past_file` | `end` is clamped to the file's length |
| `test_too_large` | with `MAX_VALUES` patched low: error says to pass a shorter start and end |

- [ ] **Step 2:** Run `uv run pytest tests/test_audio.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** `MAX_VALUES = 400_000_000` (frames x channels, about 69 minutes of 48 kHz stereo).
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: load audio files and ranges`.

### Task 2: Waveform statistics

**Files:** Create `src/rx_editor_mcp/statistics.py`, `tests/test_statistics.py`

**Consumes:** `load`, `Clip`, `to_db`.

**Produces:** `waveform_statistics(path, start=0, end=None, rms_reference="aes17") -> dict`:
- `file`, `sample_rate`, `start`, `end`, `duration`, `rms_reference`
- `channels`: a list of `{true_peak_db, sample_peak_db, max_rms_db, min_rms_db, total_rms_db, possibly_clipped_samples, dc_offset_percent}`
- `loudness`: `{max_momentary_lufs, max_short_term_lufs, integrated_lufs, loudness_range_lu}`, across all channels

`rms_reference` is `aes17` (adds 3.01 dB) or `square`.

- [ ] **Step 1: Write the failing tests** (tolerance 0.1 unless stated)

| Test | Asserts |
|---|---|
| `test_sine_levels` | 997 Hz at -20 dBFS: sample peak -20, total RMS -20 (`aes17`) and -23.01 (`square`) |
| `test_max_min_rms` | 5 s at -10 then 5 s at -30: max -10, min -30 |
| `test_true_peak_between_samples` | 12 kHz sine at 48 kHz, 45 degree phase, 0 dBFS: sample peak -3.01, true peak 0 within 0.3 |
| `test_clipped_count` | clean -6 dBFS sine gives 0; 1.5x full-scale sine gives more than 0 |
| `test_dc_offset` | constant 0.01 added: 1.0 percent within 0.01 |
| `test_loudness_reference` | stereo 1 kHz at -23 dBFS, 20 s: integrated, momentary and short-term all -23.0 |
| `test_loudness_44100_and_96000` | same result at both rates |
| `test_gating` | -23 dBFS tone with an equal length of silence: integrated stays -23.0 |
| `test_loudness_range` | 20 s at -20 then 20 s at -30: 10 within 1 |
| `test_silence` | dB and LUFS values `None`, clipped 0 |
| `test_too_short` | 0.2 s: loudness values `None`, peaks present |
| `test_channels_separate` | left -10, right -20: reported separately |

- [ ] **Step 2:** Run `uv run pytest tests/test_statistics.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.**
  - RMS: mean square smoothed with a normalized 100 ms Hann window, using full windows only.
  - True peak: `scipy.signal.resample_poly`, 4x below 96 kHz, 2x below 192 kHz, otherwise 1x. Work in overlapping blocks to limit memory. A sample counts as clipped if any of its oversampled points exceeds 1.0.
  - Loudness: BS.1770 K-weighting with coefficients derived for the file's rate, 100 ms steps, gates at -70 LUFS and -10 LU. Range uses EBU Tech 3342: gates at -70 LUFS and -20 LU, 10th to 95th percentile.
  - Channel weights: 1.0 for mono and stereo. For more than two channels, loudness is `None` with a `note`, because the channel layout is unknown.
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: measure waveform statistics`.

### Task 3: Spectrum

**Files:** Create `src/rx_editor_mcp/spectrum.py`, `tests/test_spectrum.py`

**Consumes:** `load`, `Clip`, `to_db`.

**Produces:** `spectrum(path, start=0, end=None, fft_size=16384, peaks=10) -> dict`:
- `file`, `sample_rate`, `start`, `end`, `fft_size` (the size actually used)
- `channels`: a list of `{bands: [{hz, db}], peaks: [{hz, db, note}]}`; `bands` are 1/3-octave centres from 20 Hz to Nyquist, each the highest level in that band; `peaks` run strongest first

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_peak_exact` | 440 Hz at -12 dBFS: top peak within 0.5 Hz and 0.3 dB, note `A4` |
| `test_peak_between_bins` | 1001.3 Hz: within 0.5 Hz and 0.3 dB |
| `test_two_tones` | 50 Hz at -40 and 1 kHz at -10: both found, 1 kHz first |
| `test_note_with_cents` | 445 Hz gives `A4 +20c` |
| `test_channels_separate` | different tones left and right |
| `test_short_clip` | 4096 samples: `fft_size` is 4096 |
| `test_too_short` | under 1024 samples: error says the range is too short |
| `test_bad_fft_size` | 1000 or 131072: error lists powers of two from 1024 to 65536 |
| `test_silence` | levels `None`, no peaks |

- [ ] **Step 2:** Run `uv run pytest tests/test_spectrum.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** Average power over Hann windows with 50% overlap, scaled so a full-scale sine reads 0 dB. For peaks, interpolate frequency from neighbouring bins and add the power of the bins around the peak, as RX does.
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: measure average spectrum and peaks`.

### Task 4: Export audio

**Files:** Create `src/rx_editor_mcp/export.py`, `tests/test_export.py`

**Consumes:** `load`, `RxError`.

**Produces:** `export_audio(path, format, name=None, start=0, end=None) -> dict` with `path`, `format`, `sample_rate`, `duration`, `clipped_samples`. `format` is `wav`, `flac` or `mp3`; `name` defaults to the source name. `EXPORT_DIR` is overridden in tests.

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_wav_flac_24_bit` | subtype `PCM_24`, same rate, samples match within 24-bit rounding |
| `test_mp3_320` | 10 s file is 400 kB within 5% |
| `test_mp3_resamples` | 96 kHz becomes 48 kHz, 88.2 kHz becomes 44.1 kHz, same duration |
| `test_never_overwrites` | second export is `Song (2).wav`; the first is unchanged |
| `test_source_untouched` | source bytes are identical afterwards |
| `test_range` | 2 to 5 s gives 3 s |
| `test_reports_clipping` | float audio at 1.5: `clipped_samples` above 0, output limited to full scale |
| `test_bad_names` | empty, `..`, `a/b`, `a\b`, `a:b`: `Use a plain file name without \ / : * ? " < > \|.` |
| `test_mp3_multichannel` | `MP3 supports mono or stereo only.` |
| `test_failed_write` | a write error leaves no partial file behind |

- [ ] **Step 2:** Run `uv run pytest tests/test_export.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** Write to a temporary file in the export folder, then rename it. MP3 uses constant bitrate at libsndfile's highest setting.
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: export to WAV, FLAC and MP3`.

### Task 5: Read RX history and markers

**Files:** Create `src/rx_editor_mcp/rx_files.py`, `tests/test_rx_files.py`, `tests/fixtures/history.xml`, `tests/fixtures/markers.txt`

**Produces:**
- `read_history(path) -> dict`: `rx_version`, `file`, `sample_rate`, `channels`, `edits: [{name, start, end, parameters: dict[str, str]}]`. Fields RX doesn't provide are `None`.
- `read_markers(path) -> dict`: `markers: [{name, start, end}]`; `end` is `None` for a point marker; times in seconds.

- [ ] **Step 1 (user):** In RX, open a non-private test file and apply two modules, one to a time selection. Add a point marker named `Test é` and a region. Use File > Export History as XML and Markers and Regions > Export Marker File. Note the settings used.
- [ ] **Step 2:** Read both files, remove personal paths, and save them as fixtures. If the design's fields aren't there, record what is and adjust `Produces` before writing code.
- [ ] **Step 3: Write the failing tests.** `test_history_matches_rx` and `test_markers_match_rx` assert the exact names, times and settings the user noted. `test_wrong_file` gives `This isn't an RX history export.` or `This isn't an RX marker file.` `test_xml_entities_refused` confirms an XML file declaring entities is refused.
- [ ] **Step 4:** Run `uv run pytest tests/test_rx_files.py -v`. Expected: FAIL, module missing.
- [ ] **Step 5: Implement** with `defusedxml.ElementTree`, then rerun. Expected: all pass.
- [ ] **Step 6:** Commit: `feat: read RX history and markers`.

### Task 6: MCP server

**Files:** Create `src/rx_editor_mcp/server.py`, `tests/test_server.py`, `README.md`; modify `pyproject.toml` (script `rx-editor-mcp = "rx_editor_mcp.server:main"`)

**Consumes:** the five functions above. **Produces:** five tools with the same names and parameters.

- [ ] **Step 1: Write the failing tests.** `test_exactly_five_tools`; `test_read_only_hints` (every tool except `export_audio`); `test_error_reaches_claude` (an `RxError` message appears in the tool error); `test_results_are_json` (silent file: no `NaN` or `Infinity`).
- [ ] **Step 2:** Run `uv run pytest tests/test_server.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** Descriptions say that unsaved RX edits aren't visible, and that `export_audio` is only for when the user asks for an export.
- [ ] **Step 4:** Write the README: install, register, the five tools, how to export history and markers from RX, limits.
- [ ] **Step 5:** Run `bash scripts/verify.sh`. Expected: all pass.
- [ ] **Step 6:** Commit: `feat: add RX editor MCP server`.

### Task 7: Compare with RX

- [ ] **Step 1 (user):** Pick three files: a finished mix, a quiet recording and a clipped one. For each, open Waveform Statistics with no selection, and Spectrum Analyzer over the whole file. Share screenshots, the "Calculate RMS using AES-17" and "True Peak Calculation" preferences, and the analyzer's FFT size.
- [ ] **Step 2:** Compare every value with the design's success limits. For a miss, find the cause and add a test before changing code. If it still misses, mark the value approximate in the tool's output and README, or remove it.
- [ ] **Step 3:** Set the default `rms_reference` to match the user's RX preference.
- [ ] **Step 4:** Export one file to each format. The user confirms they open in RX and sound right.
- [ ] **Step 5:** With the user's OK, register it: `claude mcp add --scope user rx-editor -- uv run --directory <repo path> rx-editor-mcp`. Start a new session and call each tool once.
- [ ] **Step 6:** Run `bash scripts/verify.sh`, commit: `docs: record comparison with RX 12`.
