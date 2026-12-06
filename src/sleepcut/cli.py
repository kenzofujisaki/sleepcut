"""sleepcut: clean a sleep-narration recording and put it on the REAPER timeline.

    sleepcut run episode.wav --script episode.txt                # approve mode
    sleepcut run episode.wav --script episode.txt --mode auto
    sleepcut apply episode_sleepcut/                            # after review

``run`` never writes next to or over the original: everything goes into
``<stem>_sleepcut/`` (or ``--out``), and the original's SHA-256 is checked
before and after.  In approve mode every edit is applied and shown as a
coloured region; delete the region of any edit you reject, then ``apply``
rebuilds the edit without those.  Flags (misread, noise) are information only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np
import soundfile as sf

from voicecut.common import sha256_file

from . import reaper
from .clicks import PAUSE_PAD_SECONDS, detect_clicks, write_repair
from .level import level, level_edits
from .report import pause_check, write_report
from .sounds import detect_sounds
from .timeline import (
    Edit,
    assemble,
    edits_from_boundary,
    edits_from_json,
    edits_to_json,
    map_edits,
    output_length,
    render,
    renumber,
    write_edit_list,
)

REVIEWABLE = {"retake", "breath", "cough", "click", "noise", "trim"}
SESSION = "sleepcut_session.json"
REPO_ENV = Path(__file__).resolve().parents[2] / ".env"


def _voicecut(audio: Path, out: Path, script: Path, room_tone: float, extra: Sequence[str]) -> Path:
    command = [
        str(Path(sys.executable).with_name("voicecut")),
        str(audio),
        "-o",
        str(out / "voicecut_edit.wav"),
        "--work-dir",
        str(out / "voicecut"),
        "--script",
        str(script),
        "--pause-policy",
        "original",
        "--room-tone-seconds",
        str(room_tone),
        "--breath-cleanup",
        "replace",
        "--overwrite",
        *extra,
    ]
    if "--env-file" not in extra:
        # voicecut reads .env from the current folder; run from an episode
        # folder it would miss the key, so point it at this repo's .env.
        command += ["--env-file", str(REPO_ENV)]
    print("running VoiceCut:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    boundary = out / "voicecut" / "05_final" / "final_boundary_plan.json"
    if not boundary.is_file():
        raise SystemExit(f"VoiceCut finished without {boundary}")
    return boundary


def _kept_spans(boundary: dict[str, Any]) -> list[tuple[float, float]]:
    rate = boundary["source_sample_rate"]
    return [
        (seg["source_start_sample"] / rate, seg["source_end_sample"] / rate)
        for seg in boundary["pieces"]
        if seg["kind"] == "source"
    ]


def _overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def detect_edits(
    boundary: dict[str, Any], audio: np.ndarray, out: Path, script_check: dict | None
) -> list[Edit]:
    rate = boundary["source_sample_rate"]
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    breath_path = out / "voicecut" / "05_final" / "breath_probabilities.npy"
    breath = np.load(breath_path) if breath_path.is_file() else None
    words, signal = boundary["words"], boundary["signal"]
    spans = _kept_spans(boundary)

    sounds = detect_sounds(mono, rate, words=words, speech_db=signal["speech_db"], spans=spans)
    labels = [(s.start, s.end, s.kind) for s in sounds]
    edits = edits_from_boundary(boundary, breath=breath, labels=labels)
    for sound in sounds:
        edits.append(
            Edit(
                "S",
                sound.kind,
                sound.action,
                sound.start,
                sound.end,
                f"{'broadband' if sound.action == 'room_tone' else 'tonal: may be a missed word'}"
                f" (flatness {sound.flatness:.2f}, peak {sound.peak_db:.0f} dB)",
            )
        )
    taken = [(s.start, s.end) for s in sounds]
    for number, click in enumerate(
        detect_clicks(mono, rate, words=words, noise_floor_db=signal["noise_floor_db"], spans=spans)
    ):
        if any(_overlaps((click.start, click.end), span) for span in taken):
            continue
        if click.in_word:
            path = out / "repairs" / f"click_{number:04d}.wav"
            window_start, _ = write_repair(audio, rate, click, path)
            edits.append(
                Edit(
                    "S",
                    "click",
                    "declick",
                    click.start,
                    click.end,
                    f"in a word, repaired in place (ratio {click.peak_ratio:.0f})",
                    repair_file=str(path),
                    repair_start=window_start,
                )
            )
        else:
            vote = ", kaivox onset agrees" if click.confirmed else ""
            edits.append(
                Edit(
                    "S",
                    "click",
                    "room_tone",
                    max(click.start - PAUSE_PAD_SECONDS, 0.0),
                    click.end + PAUSE_PAD_SECONDS,
                    f"between words (ratio {click.peak_ratio:.0f}{vote})",
                )
            )
    for difference in (script_check or {}).get("differences", []):
        if difference["kind"] != "misread" or difference["start"] is None:
            continue
        edits.append(
            Edit(
                "S",
                "misread",
                "flag",
                difference["start"],
                difference["end"],
                f"said \"{difference['spoken_text']}\", script has \"{difference['script_text']}\"",
            )
        )
    return renumber(edits)


def finish(session: dict[str, Any], out: Path, *, push: bool) -> dict[str, Any]:
    """Assemble, level, render and report the accepted edits; rebuild REAPER."""

    boundary = json.loads(Path(session["boundary"]).read_text())
    rate = boundary["source_sample_rate"]
    canonical = Path(boundary["source_audio"])
    audio, _ = sf.read(canonical, dtype="float32", always_2d=True)
    edits = edits_from_json(session["edits"])
    files = {
        edit.repair_file: sf.read(edit.repair_file, dtype="float32", always_2d=True)[0]
        for edit in edits
        if edit.repair_file
    }
    items = assemble(boundary, edits)
    items, report = level(items, audio, rate, words=boundary["words"], files=files)
    map_edits(items, edits, rate)
    final = render(items, audio, files=files)
    final_path = out / "sleepcut_final.wav"
    sf.write(final_path, final, rate, subtype="FLOAT")
    gains = level_edits(report)
    all_edits = edits + gains
    map_edits(items, gains, rate)
    write_edit_list(out / "edits.csv", all_edits)
    (out / "edits.json").write_text(json.dumps(edits_to_json(all_edits), indent=2) + "\n")
    (out / "level_report.json").write_text(json.dumps(report.to_json(), indent=2) + "\n")
    pauses = pause_check(boundary, items, rate)
    original = Path(session["original"])
    untouched = sha256_file(original) == session["original_sha256"]
    write_report(
        out / "report.md",
        session=session,
        edits=all_edits,
        level=report.to_json(),
        pauses=pauses,
        untouched=untouched,
        output_seconds=output_length(items) / rate,
    )
    if not untouched:
        print("ERROR: the original recording changed during the run.", file=sys.stderr)
    reaper_result: Any = "skipped (--no-reaper)"
    if push:
        reviewable = [edit for edit in edits if edit.type != "level"]
        regions = reaper.regions_for(reviewable, total_seconds=output_length(items) / rate)
        # Items read the original file when it holds the same samples.
        info = sf.info(str(original))
        source = original if (info.samplerate == rate and info.frames == len(audio)) else canonical
        try:
            reaper_result = reaper.build_timeline(
                source=source,
                rate=rate,
                items=items,
                regions=regions,
                source_seconds=len(audio) / rate,
                label=f"{session['mode']} edit of {original.name}",
            )
        except reaper.BridgeError as error:
            reaper_result = f"not built: {error}"
    session["reaper"] = reaper_result
    (out / SESSION).write_text(json.dumps(session, indent=2) + "\n")
    print(f"\nwrote {final_path}\nreport {out / 'report.md'}\nREAPER: {reaper_result}")
    return session


def cmd_run(args: argparse.Namespace) -> None:
    audio_path = args.audio.expanduser().resolve()
    script_path = args.script.expanduser().resolve()
    out = (args.out or audio_path.with_name(audio_path.stem + "_sleepcut")).resolve()
    if out == audio_path.parent:
        raise SystemExit("--out must be its own folder, not the recording's folder")
    out.mkdir(parents=True, exist_ok=True)
    original_sha = sha256_file(audio_path)
    boundary_path = _voicecut(audio_path, out, script_path, args.room_tone_seconds, args.voicecut_args)
    boundary = json.loads(boundary_path.read_text())
    audio, _ = sf.read(boundary["source_audio"], dtype="float32", always_2d=True)
    checks = sorted((out / "voicecut").rglob("script_check.json"))
    script_check = json.loads(checks[-1].read_text()) if checks else None
    for name in ("rerecord.md", "script_check.json"):
        found = sorted((out / "voicecut").rglob(name))
        if found:
            (out / name).write_bytes(found[-1].read_bytes())
    edits = detect_edits(boundary, audio, out, script_check)
    session = {
        "mode": args.mode,
        "original": str(audio_path),
        "original_sha256": original_sha,
        "script": str(script_path),
        "boundary": str(boundary_path),
        "edits": edits_to_json(edits),
    }
    finish(session, out, push=not args.no_reaper)
    if args.mode == "approve":
        print(
            "\nApprove mode: listen in REAPER, delete the region of every edit you"
            f" reject, then run:\n  sleepcut apply {out}"
        )


def cmd_apply(args: argparse.Namespace) -> None:
    out = args.folder.expanduser().resolve()
    session = json.loads((out / SESSION).read_text())
    present = reaper.edit_ids_in(reaper.read_regions()["regions"])
    if not present:
        raise SystemExit(
            "The open REAPER project has no sleepcut regions. Switch to the"
            " sleepcut tab first (deleting every region is not supported: use"
            " the original instead)."
        )
    edits = edits_from_json(session["edits"])
    rejected = []
    for number, edit in enumerate(edits):
        if edit.type in REVIEWABLE and edit.action != "flag" and edit.edit_id not in present:
            edits[number] = replace(edit, accepted=False)
            rejected.append(edit.edit_id)
    print(f"rejected {len(rejected)} edit(s): {', '.join(rejected) or 'none'}")
    session["edits"] = edits_to_json(edits)
    session["mode"] = "applied"
    finish(session, out, push=not args.no_reaper)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sleepcut", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="clean a recording")
    run.add_argument("audio", type=Path)
    run.add_argument("--script", type=Path, required=True, help="the text you read from")
    run.add_argument("--mode", choices=("approve", "auto"), default="approve")
    run.add_argument("--out", type=Path)
    run.add_argument("--room-tone-seconds", type=float, default=30.0)
    run.add_argument("--no-reaper", action="store_true")
    run.add_argument(
        "voicecut_args", nargs=argparse.REMAINDER, help="after --, passed to voicecut"
    )
    run.set_defaults(func=cmd_run)
    apply = sub.add_parser("apply", help="rebuild after review, without rejected edits")
    apply.add_argument("folder", type=Path)
    apply.add_argument("--no-reaper", action="store_true")
    apply.set_defaults(func=cmd_apply)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if getattr(args, "voicecut_args", None) and args.voicecut_args[0] == "--":
        args.voicecut_args = args.voicecut_args[1:]
    args.func(args)


if __name__ == "__main__":
    main()
