"""detect -> finish -> reject -> finish, on a real VoiceCut boundary plan."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import soundfile as sf

from sleepcut.cli import detect_edits, finish
from sleepcut.timeline import edits_from_json, edits_to_json
from voicecut.common import sha256_file


def _session(rendered, out: Path, script_check=None) -> dict:
    audio, boundary, manifest = rendered
    boundary_path = Path(manifest["final_boundary_plan"])
    edits = detect_edits(boundary, audio, out, script_check)
    original = Path(boundary["source_audio"])
    return {
        "mode": "approve",
        "original": str(original),
        "original_sha256": sha256_file(original),
        "script": "",
        "boundary": str(boundary_path),
        "edits": edits_to_json(edits),
    }


def test_a_full_pass_writes_everything_and_keeps_the_original(rendered, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    check = {
        "differences": [
            {"kind": "misread", "start": 6.3, "end": 6.7, "spoken_text": "river", "script_text": "stream"}
        ]
    }
    session = _session(rendered, out, check)
    finish(session, out, push=False)
    for name in ("sleepcut_final.wav", "edits.csv", "edits.json", "level_report.json", "report.md"):
        assert (out / name).is_file(), name
    report = (out / "report.md").read_text()
    assert "Original untouched (SHA-256 before = after): **yes**" in report
    assert "Changed by more than 10 ms: 0." in report
    assert "misread" in report
    rows = list(csv.DictReader((out / "edits.csv").open()))
    types = {row["type"] for row in rows}
    assert {"retake", "cough", "misread", "trim"} <= types


def test_rejecting_the_retake_puts_it_back(rendered, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    session = _session(rendered, out)
    finish(session, out, push=False)
    first = sf.info(str(out / "sleepcut_final.wav")).frames
    edits = edits_from_json(session["edits"])
    for edit in edits:
        if edit.type == "retake":
            edit.accepted = False
    session["edits"] = edits_to_json(edits)
    session["mode"] = "applied"
    finish(session, out, push=False)
    second = sf.info(str(out / "sleepcut_final.wav")).frames
    assert second > first  # the "bad" take and its pause are back
    saved = json.loads((out / "sleepcut_session.json").read_text())
    assert saved["mode"] == "applied" and saved["reaper"].startswith("skipped")
