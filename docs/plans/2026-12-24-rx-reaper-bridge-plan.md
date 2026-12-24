# RX Bridge for REAPER Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let Claude read iZotope RX 12 plugins on REAPER tracks and export the user's music, through five MCP tools.

**Architecture:** A Lua script runs inside REAPER and polls a folder for request files. A Python MCP server writes requests there and waits for JSON replies. Only the Lua script touches REAPER, so it enforces every safety rule. Rendering blocks REAPER, so an export replies "started" first and records its result in a file.

**Tech Stack:** Lua 5.4 (built into REAPER), Python 3.13 via uv, `mcp>=1.9,<2` (FastMCP), `pytest`, `lupa>=2.4` (runs the Lua code in tests against a fake `reaper` table).

**Spec:** `docs/plans/2026-12-24-rx-reaper-bridge-design.md`

## Global Constraints

- Local only, no network port. Windows 11, REAPER 7.86, RX 12 VST3.
- Never changes plugin settings, tracks or audio, and never saves the project.
- Export never overwrites a file, and restores every render setting it changes.
- Exports go to `%USERPROFILE%\Music\RX Bridge Exports`.
- Plugins are addressed by FX GUID, never by position alone.
- Expired requests are never run. No arbitrary scripts, no access to non-RX plugins.
- Track FX only, master track included. Not take FX, input FX or FX inside containers.
- Shared folder: `%USERPROFILE%\.rx-bridge`. Not AppData: the Claude app can redirect new folders there to a private copy REAPER can't see.
- Work on branch `feat/rx-bridge`. Show `git diff` before each commit. No AI attribution in commits. Do not push.

## Review Focus

- A request left behind while REAPER was closed: discarded on start, never run (Task 2).
- The focused plugin is not RX, or is a take FX: clear error, nothing read (Task 3).
- The user renamed the plugin instance: still recognised as RX (Task 3).
- The render fails or is cancelled: reported as failed, render settings restored (Task 4).
- Names with quotes, backslashes, accents or REAPER's `$` wildcards: text arrives intact, unsafe file names are refused (Tasks 2 and 4).

## Files

| File | Responsibility |
|---|---|
| `reaper/rx_probe.lua` | Throwaway gate script |
| `reaper/rx_bridge.lua` | Everything that runs inside REAPER |
| `src/rx_reaper_mcp/client.py` | File exchange, timeouts, errors |
| `src/rx_reaper_mcp/server.py` | The five MCP tools |
| `tests/fake_reaper.py` | Fake `reaper` table and Lua loader |
| `tests/test_lua_protocol.py`, `test_lua_plugins.py`, `test_lua_export.py`, `test_client.py`, `test_server.py` | Tests |
| `scripts/verify.sh` | `uv run pytest -q` |

## Protocol

- Request: `requests/<id>.req`, UTF-8 `key=value` lines. `<id>` is a uuid4 hex. Keys: `op`, `expires` (Unix seconds, integer), then the operation's arguments.
- Reply: `replies/<id>.json`, either `{"ok":true,"data":{...}}` or `{"ok":false,"error":"<message>"}`.
- Export result: `exports/<id>.json`, `{"state":"rendering"|"done"|"failed","path":str,"stats":str,"error":str}`. The export's id is its request id.
- Both sides write `<name>.tmp`, remove any old target, then rename, so no one reads a partial file.
- Lua polls every 0.1 s and claims a request by renaming it to `<id>.taken`, then deletes it.
- `expires` is send time + 3 s. The client waits 5 s.
- Operations: `ping`, `list`, `get` (optional `guid`), `export` (`name`, `format`, `range`).

---

### Task 1: Gate - see what RX exposes

**Files:** Create `reaper/rx_probe.lua`, `.gitignore`

**Produces:** a go/no-go decision, the real `fx_ident` text (Task 3), and the two `RENDER_FORMAT` strings (Task 4).

- [ ] **Step 1:** `git init -b main`, commit the two docs in `docs/plans/`, then `git switch -c feat/rx-bridge`.
- [ ] **Step 2: Write `rx_probe.lua`.** Append to `%USERPROFILE%\.rx-bridge\probe.txt`: the project's `RENDER_FORMAT`, then for every FX on every track its name, `fx_ident` (via `TrackFX_GetNamedConfigParm`), GUID, and each parameter's index, name, normalized value and `TrackFX_GetFormattedParamValue`. Finish with a message box giving the path. It changes nothing in the project.
- [ ] **Step 3:** Copy it to `%USERPROFILE%\.rx-bridge\rx_probe.lua`.
- [ ] **Step 4 (user):** In REAPER, open Options > Preferences > Plug-ins > VST and rescan. In a test project, put RX 12 De-click and RX 12 Voice De-noise on a track. In File > Render choose WAV, 24-bit, and save the settings without rendering. Open Actions > Show action list > New action > Load ReaScript, choose the probe, and run it.
- [ ] **Step 5 (user):** Move one main control in each plugin, switch the render format to MP3, 320 kbps CBR, save the settings, and run it again.
- [ ] **Step 6: Decide.** GO only if, for both plugins, the main controls appear under recognisable names, their displayed values match the window, and the moved control's value changed. Otherwise STOP and ask the user whether export alone is worth building.
- [ ] **Step 7:** Commit: `test: add RX parameter probe`. Record the `fx_ident` text and both format strings in the commit body.

### Task 2: Lua message loop

**Files:** Create `reaper/rx_bridge.lua`, `tests/fake_reaper.py`, `tests/test_lua_protocol.py`, `pyproject.toml`, `.python-version` (3.13), `scripts/verify.sh`

**Interfaces - Produces:**
- Lua module `M`, returned by the file: `M.parse_request(text) -> table`, `M.encode_json(value) -> string`, `M.array(t) -> t` (marks a list so an empty one encodes as `[]`), `M.handlers[op](req) -> data` (raises `error({msg=...})` for user-facing errors), `M.after_reply(fn)` (runs `fn` on the next tick, once the reply is written), `M.write_file(path, text)`, `M.start(dir)`, `M.tick()`.
- The file calls `M.start()` itself unless global `RX_BRIDGE_TEST` is true.
- Python `load_bridge(tmp_path, project) -> Bridge` with `.send(op, expires_in=3, **args) -> str`, `.tick(advance=0.1)`, `.reply(id) -> dict | None`, `.lua_encode(value) -> str`, `.break_handler(op)`. The fake clock drives both `reaper.time_precise` and `os.time`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ping(bridge):
    i = bridge.send("ping"); bridge.tick()
    assert bridge.reply(i) == {"ok": True, "data": {"version": 1}}

def test_expired_request_is_dropped(bridge):
    i = bridge.send("ping", expires_in=-1); bridge.tick()
    assert bridge.reply(i) is None
    assert not list(bridge.requests.iterdir())

def test_start_discards_leftovers(tmp_path, project):
    (tmp_path / "requests").mkdir()
    (tmp_path / "requests" / "old.req").write_text("op=ping\nexpires=9999999999\n")
    b = load_bridge(tmp_path, project); b.tick()
    assert b.reply("old") is None

def test_unknown_op(bridge):
    i = bridge.send("run_script"); bridge.tick()
    assert bridge.reply(i) == {"ok": False, "error": "Unknown operation: run_script"}

def test_json_text_survives(bridge):
    s = 'Vox "é" C:\\a\tb'
    assert json.loads(bridge.lua_encode(s)) == s

def test_handler_crash_keeps_loop_alive(bridge):
    bridge.break_handler("ping"); i = bridge.send("ping"); bridge.tick()
    assert bridge.reply(i)["ok"] is False
    j = bridge.send("nope"); bridge.tick()
    assert bridge.reply(j)["ok"] is False
```

- [ ] **Step 2:** Run `uv run pytest tests/test_lua_protocol.py -v`. Expected: FAIL, bridge file missing.
- [ ] **Step 3: Implement the loop.** `tick` wraps each handler in `pcall` and re-arms with `reaper.defer`. Call `reaper.EnumerateFiles(dir, -1)` before listing, because REAPER caches directory contents. Collect names before renaming anything.
- [ ] **Step 4:** Run the same command. Expected: 6 passed.
- [ ] **Step 5:** Commit: `feat: add REAPER message loop`.

### Task 3: Read RX plugins

**Files:** Modify `reaper/rx_bridge.lua`, `tests/fake_reaper.py`; create `tests/test_lua_plugins.py`

**Interfaces:**
- Consumes: `M.handlers`, `M.array` from Task 2.
- Produces reply data:
  - `list`: `{"plugins":[{"guid","name","track_number","track_name","position","enabled","offline","focused"}]}`. Master is `track_number` 0 and comes first; `position` starts at 1.
  - `get`: `{"plugin":{...same fields},"parameters":[{"index","name","display","value"}]}`

Rules:
- RX means `fx_ident` matches `RX 12 [^\/]*%.vst3`, ignoring case. Correct the pattern if Task 1 showed something else.
- Focus comes from `reaper.GetTouchedOrFocusedFX(1)`. Accept a plugin that is open but no longer focused, since the user will have switched to Claude.

- [ ] **Step 1: Write the failing tests.** The `project` fixture has track 1 "Vox" with ReaEQ then De-click (renamed "My clicks", GUID `{A}`), and master with Voice De-noise (`{B}`).

| Test | Asserts |
|---|---|
| `test_list_only_rx` | GUIDs are `["{B}", "{A}"]`; `{B}` has `track_number` 0; `{A}` has `position` 2 |
| `test_list_empty_project` | `plugins` is `[]` |
| `test_get_uses_focused` | `{A}` focused, no guid: returns `{A}` with every parameter |
| `test_get_open_but_unfocused` | focus result has `parm` = 1: still returns `{A}` |
| `test_get_nothing_focused` | error `No RX plugin is focused. Open one in REAPER, or pass a guid from list_rx_plugins.` |
| `test_get_focused_not_rx`, `test_get_focused_take_fx` | same error |
| `test_get_after_reorder` | `{A}` moved to position 1: guid `{A}` still returns De-click |
| `test_get_deleted_plugin` | error `That plugin is no longer in the project.` |
| `test_get_non_rx_guid` | error `That plugin is not an RX 12 plugin.` |
| `test_get_offline_plugin` | error `That plugin is offline in REAPER.` |

- [ ] **Step 2:** Run `uv run pytest tests/test_lua_plugins.py -v`. Expected: FAIL, unknown operations.
- [ ] **Step 3: Implement** `M.handlers.list` and `M.handlers.get`.
- [ ] **Step 4:** Run `bash scripts/verify.sh`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: read RX parameters`.

### Task 4: Export music

**Files:** Modify `reaper/rx_bridge.lua`, `tests/fake_reaper.py`; create `tests/test_lua_export.py`

**Interfaces:**
- Consumes: `M.handlers`, `M.after_reply`, `M.write_file` from Task 2.
- Produces: `export` replies `{"export_id":str,"path":str}` and writes `exports/<id>.json` as the Protocol describes.
- `M.export_dir` defaults to the Exports folder above; tests override it.

Temporary render settings, all restored afterwards whatever happens:

| Setting | Value |
|---|---|
| `RENDER_SETTINGS`, `RENDER_ADDTOPROJ`, `RENDER_NORMALIZE`, `RENDER_SRATE` | 0 (master mix, not added to the project, no processing, project sample rate) |
| `RENDER_BOUNDSFLAG` | 1 for `project`, 2 for `time_selection` |
| `RENDER_TAILFLAG`, `RENDER_TAILMS` | 2 and 2000 for `project`, so reverb isn't cut off; 0 and 0 for `time_selection` |
| `RENDER_CHANNELS` | 2 |
| `RENDER_FILE`, `RENDER_PATTERN` | export folder, file name without extension |
| `RENDER_FORMAT`, `RENDER_FORMAT2` | the string from Task 1 for `wav` or `mp3`, and empty |

Render with action 42230 (render with the most recent settings, close the dialog when done). Then read `RENDER_STATS` with an empty value, which returns stats without starting another render.

- [ ] **Step 1: Write the failing tests**

| Test | Asserts |
|---|---|
| `test_export_replies_before_rendering` | reply has the path and state is `rendering` while no action has run; after another tick, state is `done` with `path` and `stats` |
| `test_export_settings` | at render time the settings equal the table, for `wav` + `project` and `mp3` + `time_selection` |
| `test_settings_restored` | every setting equals its original after success, after a render error, and after a render that creates no file |
| `test_never_overwrites` | `Song.wav` exists: path ends `Song (2).wav`, original bytes unchanged |
| `test_no_file_means_failed` | state `failed`, error `REAPER did not create the file. The render may have been cancelled.` |
| `test_bad_names` | empty, `..`, `a/b`, `a\b`, `a:b`, `$track`: error `Use a plain file name without \ / : * ? " < > \| or $.`; nothing rendered |
| `test_bad_format_or_range` | error lists the allowed values |
| `test_empty_project` | error `The project is empty.` |
| `test_no_time_selection` | error `There is no time selection in REAPER.` |
| `test_refuses_while_recording` | `GetPlayState()&4`: error `REAPER is recording.` |
| `test_project_switched` | active project changed before the render: state `failed`, nothing rendered |

- [ ] **Step 2:** Run `uv run pytest tests/test_lua_export.py -v`. Expected: FAIL, unknown operation.
- [ ] **Step 3: Implement** `M.handlers.export`. Validate, pick a free file name and write state `rendering`, then render in `M.after_reply`. Before rendering, check that `RENDER_TARGETS` equals the chosen path; otherwise fail without rendering. Run the render in `pcall` and restore settings outside it.
- [ ] **Step 4:** Run `bash scripts/verify.sh`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat: export music from REAPER`.

### Task 5: Python client

**Files:** Create `src/rx_reaper_mcp/__init__.py`, `src/rx_reaper_mcp/client.py`, `tests/test_client.py`

**Interfaces - Produces:**
- `class BridgeError(Exception)`
- `class BridgeClient: __init__(self, root: Path, wait: float = 5.0, ttl: int = 3)`
- `BridgeClient.call(self, op: str, **args: str) -> dict` returns `data`, raises `BridgeError` otherwise.
- `BridgeClient.export_status(self, export_id: str) -> dict` reads the export file directly, because REAPER can't answer while rendering.
- `reaper_running() -> bool`, using `tasklist /FI "IMAGENAME eq reaper.exe"`.

- [ ] **Step 1: Write the failing tests.** A thread plays the REAPER side.

| Test | Asserts |
|---|---|
| `test_roundtrip` | returns `data`; both files are gone afterwards |
| `test_error_reply` | raises `BridgeError` with the reply's message |
| `test_timeout_not_picked_up` | request file deleted; message contains `Nothing was run` |
| `test_timeout_after_pickup` | request already taken; message contains `may still finish` |
| `test_rejects_newline_in_argument` | `ValueError`; no file written |
| `test_cleans_old_replies` | a reply older than 60 s is deleted on the next call |
| `test_export_status_reads_file` | returns the file's content |
| `test_export_status_bad_id` | `../x` and an unknown id: `BridgeError` `Unknown export.` |
| `test_export_status_reaper_closed` | state `rendering` with REAPER not running: returns `failed`, error `REAPER closed during the export.` |

- [ ] **Step 2:** Run `uv run pytest tests/test_client.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** On timeout, delete the request file: if that succeeds it was never picked up, and if it's already gone the outcome is unknown. Accept only 32-character hex export ids.
- [ ] **Step 4:** Run the same command. Expected: 9 passed.
- [ ] **Step 5:** Commit: `feat: add bridge client`.

### Task 6: MCP server

**Files:** Create `src/rx_reaper_mcp/server.py`, `tests/test_server.py`, `README.md`; modify `pyproject.toml` (script `rx-reaper-mcp = "rx_reaper_mcp.server:main"`)

**Interfaces:**
- Consumes: `BridgeClient.call`, `BridgeClient.export_status`, `BridgeError`, `reaper_running`.
- Produces tools:
  - `rx_status() -> dict`: `{"reaper_running": bool, "script_responding": bool, "hint": str}`
  - `list_rx_plugins() -> dict`
  - `get_rx_parameters(guid: str | None = None) -> dict`
  - `export_music(name: str, format: Literal["wav", "mp3"] = "wav", range: Literal["project", "time_selection"] = "project") -> dict`
  - `get_export_status(export_id: str) -> dict`

- [ ] **Step 1: Write the failing tests**
  - `test_exactly_five_tools`: the tool names equal the five above, and none contains `set`.
  - `test_status_states`: REAPER closed gives hint `Start REAPER.`; running but silent gives `Run rx_bridge.lua from REAPER's action list. If an export is running or a dialog is open, wait or close it.`; responding gives an empty hint. It never raises.
  - `test_export_arguments`: the client receives `op="export"` with `name`, `format`, `range`.
  - `test_bridge_error_reaches_claude`: a `BridgeError` message appears in the tool error.
- [ ] **Step 2:** Run `uv run pytest tests/test_server.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** Mark every tool except `export_music` `readOnlyHint=True`. The `export_music` description says to use it only when the user asks for an export, that REAPER is busy while it renders, and to follow up with `get_export_status`.
- [ ] **Step 4:** Write the README: copy the script, load it, register the server, the five tools, version 1 limits.
- [ ] **Step 5:** Run `bash scripts/verify.sh`. Expected: all pass.
- [ ] **Step 6:** Commit: `feat: add RX MCP server`.

### Task 7: Try it for real

**Files:** Modify `README.md` if any step differs in practice; delete `reaper/rx_probe.lua`

- [ ] **Step 1:** Copy `rx_bridge.lua` to `%USERPROFILE%\.rx-bridge\`. The user loads and runs it from REAPER's action list, in a test project.
- [ ] **Step 2:** With the user's OK, register the server: `claude mcp add --scope user rx-reaper -- uv run --directory <repo path> rx-reaper-mcp`. Start a new session so the tools load.
- [ ] **Step 3: Read.** For De-click and Voice De-noise, five displayed values each match the plugin window.
- [ ] **Step 4: Focus.** Click into an RX window, switch to Claude, and call `get_rx_parameters` with no guid. It returns that plugin.
- [ ] **Step 5: Export.** Export the project as WAV and MP3, and a time selection as WAV. Each file plays, has the expected length and format, and sounds like REAPER's own render.
- [ ] **Step 6: Settings.** REAPER's render dialog shows the same settings as before the exports. Exporting the same name twice leaves both files.
- [ ] **Step 7: Cancel.** Cancel an export in REAPER. The status is `failed` and the render settings are restored. If a partial file is left and reported as `done`, compare its length with the expected length before calling an export done, and add a test for it.
- [ ] **Step 8:** Remove the probe, run `bash scripts/verify.sh`, commit: `chore: remove probe after live check`.
