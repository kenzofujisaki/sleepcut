"""The REAPER script: run against a fake ``reaper`` table in a real Lua."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sleepcut.reaper import LUA_LIB, edit_ids_in, regions_for, timeline_lua
from sleepcut.timeline import Edit, Item, place

LUA = shutil.which("lua")

FAKE_REAPER = r"""
local log = { items = {}, markers = {}, tracks = {}, srate = nil }
local tabs, cur = 1, nil
reaper = {}
function reaper.EnumProjects(i) if i < tabs then return true end return nil end
function reaper.Main_OnCommand(cmd) if cmd == 40859 then tabs = tabs + 1 end end
function reaper.Undo_BeginBlock() end
function reaper.Undo_EndBlock(label) log.undo = label end
function reaper.UpdateArrange() end
function reaper.GetSetProjectInfo(_, key, value) if key == "PROJECT_SRATE" then log.srate = value end end
function reaper.CountTracks() return #log.tracks end
function reaper.InsertTrackAtIndex() log.tracks[#log.tracks + 1] = { items = {} } end
function reaper.GetTrack(_, i) return log.tracks[i + 1] end
function reaper.GetSetMediaTrackInfo_String(tr, key, value) tr.name = value end
function reaper.SetMediaTrackInfo_Value(tr, key, value) tr[key] = value end
function reaper.AddMediaItemToTrack(tr) local it = { take = {} }; tr.items[#tr.items + 1] = it; return it end
function reaper.AddTakeToMediaItem(it) return it.take end
function reaper.PCM_Source_CreateFromFile(path) return path end
function reaper.SetMediaItemTake_Source(take, src) take.source = src end
function reaper.SetMediaItemInfo_Value(it, key, value) it[key] = value end
function reaper.SetMediaItemTakeInfo_Value(take, key, value) take[key] = value end
function reaper.GetSetMediaItemInfo_String(it, key, value) it[key] = value end
function reaper.ColorToNative(r, g, b) return r * 65536 + g * 256 + b end
function reaper.AddProjectMarker2(_, isrgn, a, b, name, _, colour)
  log.markers[#log.markers + 1] = { a = a, b = b, name = name, colour = colour }
end
"""


def _run(body: str) -> dict:
    script = (
        LUA_LIB
        + FAKE_REAPER
        + "local result = (function()\n"
        + body
        + "\nend)()\n"
        + "print(enc({ result = result, log = log }))\n"
    )
    done = subprocess.run([LUA, "-"], input=script, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.skipif(LUA is None, reason="no lua interpreter")
def test_items_regions_and_the_muted_original(tmp_path: Path) -> None:
    rate = 48_000
    items = place(
        [
            Item("source", 0, rate, 0, 480, stands_for=(0, rate)),
            Item("room_tone", 2 * rate, rate // 2, 480, 480, edit_id="E0002"),
            Item("repair", 100, 960, 192, 192, file=str(tmp_path / 'it\'s "q".wav'), edit_id="E0003"),
            Item("source", 3 * rate, rate, 480, 0, gain_db=-6.0, stands_for=(3 * rate, 4 * rate)),
        ]
    )
    edits = [
        Edit("E0002", "breath", "room_tone", 1.0, 1.5, "breath p=0.91", output_start=0.99, output_end=1.49),
        Edit("E0003", "retake", "cut", 5.0, 9.0, "removed: the bad take", output_start=2.0, output_end=2.0),
    ]
    regions = regions_for(edits, total_seconds=10.0)
    source = tmp_path / "episode 1.wav"
    result = _run(
        timeline_lua(
            source=source,
            rate=rate,
            items=items,
            regions=regions,
            label="sleepcut: test",
            source_seconds=600.0,
        )
    )
    log = result["log"]
    assert log["srate"] == rate and log["undo"] == "sleepcut: test"
    edit, original = log["tracks"]
    assert edit["name"] == "sleepcut edit" and original["B_MUTE"] == 1
    assert len(edit["items"]) == 4
    first, tone, repair, last = edit["items"]
    assert first["take"]["source"] == str(source)
    assert tone["take"]["D_STARTOFFS"] == pytest.approx(2.0)
    assert tone["D_POSITION"] == pytest.approx(1.0 - 0.01)  # overlaps by the fade
    assert tone["C_FADEINSHAPE"] == 0 and tone["D_FADEINLEN"] == pytest.approx(0.01)
    assert repair["take"]["source"].endswith('it\'s "q".wav')
    assert last["take"]["D_VOL"] == pytest.approx(10 ** (-6 / 20))
    assert original["items"][0]["D_LENGTH"] == 600.0
    names = [marker["name"] for marker in log["markers"]]
    assert names[0].startswith("E0002 breath")
    # A cut is a point; its region is widened so it can be seen.
    cut = log["markers"][1]
    assert cut["b"] - cut["a"] == pytest.approx(0.5)


def test_region_names_carry_the_edit_id() -> None:
    regions = [{"name": "E0012 retake: removed x"}, {"name": "my own marker"}, {"name": "E12 x"}]
    assert edit_ids_in(regions) == {"E0012"}
