"""Put a sleepcut edit on the REAPER timeline, and read Kevin's verdicts back.

The transport (``lua_str``, ``LUA_LIB``, ``run_lua``) is copied from Kevin's
timeline tool, ``kaimusic-808/services/reaper/reaper_bridge.py`` (checked on
REAPER 7.86): a Lua file passed with ``-nonewinst`` runs as a ReaScript inside
the running REAPER and writes a JSON reply file.  Standard library only.

Added here:

* ``build_timeline``: a NEW project tab (never Kevin's open project) with
  - track "sleepcut edit": one media item per timeline item, with take start
    offset, length, linear fades (shape 0, matching sleepcut's renderer) and
    take volume.  Every item reads the ORIGINAL file (or a repair snippet)
    read-only: the edit is non-destructive item edits, never a changed WAV;
  - track "original (muted)": the untouched recording, for A/B;
  - one coloured region per edit, named ``E0012 retake: ...``.
* ``read_regions``: the regions now in the project, so ``sleepcut apply`` can
  treat a deleted region as a rejected edit.

Everything is one undo step named "sleepcut: ...".
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence

from .timeline import Edit, Item

REAPER = os.environ.get("REAPER_APP", "/Applications/REAPER.app/Contents/MacOS/REAPER")
UNDO_PREFIX = "sleepcut: "
EDIT_TRACK = "sleepcut edit"
ORIGINAL_TRACK = "original (muted)"
MIN_REGION_SECONDS = 0.5  # a cut is a point; widen it so it can be seen and deleted

# Region colours (r, g, b).
COLOURS = {
    "retake": (220, 60, 60),
    "breath": (70, 130, 220),
    "click": (230, 200, 40),
    "cough": (240, 140, 40),
    "misread": (160, 80, 200),
    "noise": (140, 140, 140),
    "trim": (90, 90, 90),
    "level": (60, 170, 110),
}


class BridgeError(RuntimeError):
    pass


def lua_str(text: str) -> str:
    """A Lua string literal for any text: track names, file paths."""
    out = ['"']
    for ch in text:
        code = ord(ch)
        if ch in '"\\':
            out.append("\\" + ch)
        elif code < 32 or code == 127:
            out.append(f"\\{code:03d}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


# Shared Lua: a JSON encoder (copied from reaper_bridge.py).
LUA_LIB = r"""
local function enc(v)
  local t = type(v)
  if v == nil then return "null"
  elseif t == "boolean" then return v and "true" or "false"
  elseif t == "number" then
    if v ~= v or v == math.huge or v == -math.huge then return "null" end
    return string.format("%.10g", v)
  elseif t == "string" then
    return '"' .. v:gsub('[%c"\\]', function(c)
      if c == '"' then return '\\"' elseif c == "\\" then return "\\\\" end
      return string.format("\\u%04x", c:byte())
    end) .. '"'
  elseif t == "table" then
    local n, count = #v, 0
    for _ in pairs(v) do count = count + 1 end
    local parts = {}
    if count == n then
      for i = 1, n do parts[i] = enc(v[i]) end
      return "[" .. table.concat(parts, ",") .. "]"
    end
    for k, val in pairs(v) do parts[#parts + 1] = enc(tostring(k)) .. ":" .. enc(val) end
    return "{" .. table.concat(parts, ",") .. "}"
  end
  return enc(tostring(v))
end
"""


def _reaper_running() -> bool:
    return subprocess.run(["pgrep", "-x", "REAPER"], capture_output=True).returncode == 0


def run_lua(body: str, timeout: float = 60.0) -> object:
    """Run ``body`` (Lua that returns a value) inside REAPER and return the value."""
    if not _reaper_running():
        raise BridgeError("REAPER is not running. Open it first.")
    folder = Path(tempfile.mkdtemp(prefix="sleepcut-reaper-"))
    script, reply = folder / "run.lua", folder / "reply.json"
    script.write_text(
        LUA_LIB
        + f"\nlocal OUT = {lua_str(str(reply))}\n"
        + "local ok, res = pcall(function()\n" + body + "\nend)\n"
        + "local f = io.open(OUT .. '.tmp', 'w')\n"
        + "f:write(enc(ok and { ok = true, result = res } or { ok = false, error = tostring(res) }))\n"
        + "f:close()\nos.rename(OUT .. '.tmp', OUT)\n"
        + "reaper.defer(function() end)\n",
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [REAPER, "-nonewinst", "-noactivate", str(script)], capture_output=True, timeout=timeout
        )
        deadline = time.monotonic() + timeout
        while not reply.exists():
            if time.monotonic() > deadline:
                raise BridgeError(
                    f"no reply from REAPER after {timeout:.0f} s. A dialog may be open in REAPER."
                )
            time.sleep(0.1)
        answer = json.loads(reply.read_text(encoding="utf-8", errors="replace"))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not answer.get("ok"):
        raise BridgeError(answer.get("error", "unknown error in REAPER"))
    return answer.get("result")


# ---------------------------------------------------------------------------
# Building the project


@dataclass(frozen=True)
class Region:
    edit_id: str
    start: float
    end: float
    name: str
    colour: tuple[int, int, int]


def regions_for(edits: Sequence[Edit], *, total_seconds: float) -> list[Region]:
    """One region per edit, on the OUTPUT timeline."""

    regions = []
    for edit in edits:
        if edit.output_start is None:
            continue
        start, end = edit.output_start, edit.output_end or edit.output_start
        if end - start < MIN_REGION_SECONDS:
            middle = (start + end) / 2
            start = max(middle - MIN_REGION_SECONDS / 2, 0.0)
            end = min(start + MIN_REGION_SECONDS, total_seconds)
        detail = edit.detail if len(edit.detail) <= 60 else edit.detail[:57] + "..."
        regions.append(
            Region(
                edit.edit_id,
                start,
                end,
                f"{edit.edit_id} {edit.type}: {detail}",
                COLOURS.get(edit.type, COLOURS["noise"]),
            )
        )
    return regions


def _lua_number(value: float) -> str:
    return repr(float(value))


def timeline_lua(
    *,
    source: Path,
    rate: int,
    items: Sequence[Item],
    regions: Sequence[Region],
    label: str,
    source_seconds: float,
) -> str:
    """The Lua body that builds the project.  Pure, so it is testable."""

    files = sorted({str(source)} | {item.file for item in items if item.file})
    file_index = {path: number for number, path in enumerate(files, 1)}
    rows = []
    for item in items:
        path = item.file or str(source)
        rows.append(
            "{%d,%s,%s,%s,%s,%s,%s,%s}"
            % (
                file_index[path],
                _lua_number(item.position / rate),
                _lua_number(item.length / rate),
                _lua_number(item.file_offset / rate),
                _lua_number(item.fade_in / rate),
                _lua_number(item.fade_out / rate),
                _lua_number(10 ** (item.gain_db / 20)),
                lua_str(item.edit_id or ""),
            )
        )
    region_rows = [
        "{%s,%s,%s,%d,%d,%d}"
        % (_lua_number(r.start), _lua_number(r.end), lua_str(r.name), *r.colour)
        for r in regions
    ]
    return f"""
local FILES = {{{",".join(lua_str(path) for path in files)}}}
local ITEMS = {{
{(",\n").join(rows)}
}}
local REGIONS = {{
{(",\n").join(region_rows)}
}}
local function tabs() local n = 0; while reaper.EnumProjects(n, "") do n = n + 1 end; return n end
local before = tabs()
reaper.Main_OnCommand(40859, 0) -- File: New project tab
if tabs() ~= before + 1 then error("REAPER did not open a new project tab", 0) end
reaper.Undo_BeginBlock()
reaper.GetSetProjectInfo(0, "PROJECT_SRATE", {rate}, true)
reaper.GetSetProjectInfo(0, "PROJECT_SRATE_USE", 1, true)
local function new_track(name)
  reaper.InsertTrackAtIndex(reaper.CountTracks(0), true)
  local tr = reaper.GetTrack(0, reaper.CountTracks(0) - 1)
  reaper.GetSetMediaTrackInfo_String(tr, "P_NAME", name, true)
  return tr
end
local function add_item(tr, file, pos, len, offs, fin, fout, vol, note)
  local it = reaper.AddMediaItemToTrack(tr)
  local take = reaper.AddTakeToMediaItem(it)
  local src = reaper.PCM_Source_CreateFromFile(FILES[file])
  if not src then error("REAPER cannot read " .. FILES[file], 0) end
  reaper.SetMediaItemTake_Source(take, src)
  reaper.SetMediaItemInfo_Value(it, "D_POSITION", pos)
  reaper.SetMediaItemInfo_Value(it, "D_LENGTH", len)
  reaper.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", offs)
  reaper.SetMediaItemTakeInfo_Value(take, "D_VOL", vol)
  reaper.SetMediaItemInfo_Value(it, "D_FADEINLEN", fin)
  reaper.SetMediaItemInfo_Value(it, "D_FADEOUTLEN", fout)
  reaper.SetMediaItemInfo_Value(it, "C_FADEINSHAPE", 0)
  reaper.SetMediaItemInfo_Value(it, "C_FADEOUTSHAPE", 0)
  reaper.SetMediaItemInfo_Value(it, "D_FADEINLEN_AUTO", 0)
  reaper.SetMediaItemInfo_Value(it, "D_FADEOUTLEN_AUTO", 0)
  if note ~= "" then reaper.GetSetMediaItemInfo_String(it, "P_NOTES", note, true) end
  return it
end
local edit = new_track({lua_str(EDIT_TRACK)})
for _, r in ipairs(ITEMS) do add_item(edit, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]) end
local original = new_track({lua_str(ORIGINAL_TRACK)})
add_item(original, 1, 0, {_lua_number(source_seconds)}, 0, 0, 0, 1, "")
reaper.SetMediaTrackInfo_Value(original, "B_MUTE", 1)
for _, g in ipairs(REGIONS) do
  reaper.AddProjectMarker2(0, true, g[1], g[2], g[3], -1, reaper.ColorToNative(g[4], g[5], g[6]) | 0x1000000)
end
reaper.Undo_EndBlock({lua_str(label)}, -1)
reaper.UpdateArrange()
return {{ items = #ITEMS, regions = #REGIONS, tabs = tabs() }}
"""


def build_timeline(
    *,
    source: Path,
    rate: int,
    items: Sequence[Item],
    regions: Sequence[Region],
    source_seconds: float,
    label: str = "build edit",
) -> dict:
    body = timeline_lua(
        source=source.resolve(),
        rate=rate,
        items=items,
        regions=regions,
        label=UNDO_PREFIX + label,
        source_seconds=source_seconds,
    )
    return run_lua(body, timeout=120.0)  # type: ignore[return-value]


def save_project(path: Path) -> dict:
    return run_lua(  # type: ignore[return-value]
        f"reaper.Main_SaveProjectEx(0, {lua_str(str(path.resolve()))}, 0)\n"
        f"return {{ saved = {lua_str(str(path.resolve()))} }}"
    )


READ_REGIONS_LUA = """
local out = {}
local i = 0
while true do
  local ok, isrgn, pos, rgnend, name = reaper.EnumProjectMarkers3(0, i)
  if ok == 0 then break end
  if isrgn then out[#out + 1] = { start = pos, ["end"] = rgnend, name = name } end
  i = i + 1
end
local _, path = reaper.EnumProjects(-1, "")
return { project = path, regions = out }
"""


def edit_ids_in(regions: Sequence[dict]) -> set[str]:
    """Edit ids named by regions ("E0012 retake: ..." gives E0012)."""

    ids = set()
    for region in regions:
        head = str(region.get("name", "")).split(" ", 1)[0]
        if len(head) == 5 and head[0] in "ELS" and head[1:].isdigit():
            ids.add(head)
    return ids


def read_regions() -> dict:
    return run_lua(READ_REGIONS_LUA)  # type: ignore[return-value]


def render_project(folder: Path, name: str) -> Path:
    """Render the open project to folder/name.wav (for a null test).

    Copied from reaper_bridge.render: action 42230 renders with the most
    recent render settings and closes the dialog.  The muted original track
    stays out of the render.
    """

    folder = folder.expanduser().resolve()
    target = folder / f"{name}.wav"
    if target.exists():
        raise BridgeError(f"{target} exists")
    run_lua(
        f"""
local _, old_file = reaper.GetSetProjectInfo_String(0, "RENDER_FILE", "", false)
local _, old_pattern = reaper.GetSetProjectInfo_String(0, "RENDER_PATTERN", "", false)
reaper.GetSetProjectInfo_String(0, "RENDER_FILE", {lua_str(str(folder))}, true)
reaper.GetSetProjectInfo_String(0, "RENDER_PATTERN", {lua_str(name)}, true)
reaper.Main_OnCommand(42230, 0)
reaper.GetSetProjectInfo_String(0, "RENDER_FILE", old_file, true)
reaper.GetSetProjectInfo_String(0, "RENDER_PATTERN", old_pattern, true)
return true
""",
        timeout=300,
    )
    if not target.exists():
        raise BridgeError(f"REAPER finished but {target} is missing. Check the render format.")
    return target
