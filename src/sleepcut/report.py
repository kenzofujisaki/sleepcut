"""The run report: what was changed, what was only flagged, and the checks.

``pause_check`` measures every pause between two kept words in the source and
again in the edit.  A pause with no cut inside must come out the same length
(VoiceCut's "original" pause policy plus sleepcut's length-preserving
overlays).  A pause at a cut is reported separately: there the gap is the
narrator's own pause around the kept words, not a recorded one.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from .timeline import Edit, Item, source_to_output

MIN_PAUSE_SECONDS = 0.25
PAUSE_TOLERANCE_SECONDS = 0.010


@dataclass(frozen=True)
class Pause:
    source_at: float  # where the pause starts in the original
    output_at: float
    source_seconds: float
    output_seconds: float
    across_cut: bool

    @property
    def change(self) -> float:
        return self.output_seconds - self.source_seconds


def pause_check(boundary: dict[str, Any], items: Sequence[Item], rate: int) -> list[Pause]:
    words = boundary["words"]
    placed = []
    for index, word in enumerate(words):
        start = source_to_output(items, float(word["core_start"]), rate)
        end = source_to_output(items, float(word["core_end"]) - 1 / rate, rate)
        if start is not None and end is not None:
            placed.append((index, word, start, end))
    pauses = []
    for (i, left, _, left_out), (j, right, right_out, _) in zip(placed, placed[1:], strict=False):
        source = float(right["core_start"]) - float(left["core_end"])
        output = right_out - left_out
        across = j != i + 1
        if max(source, output) >= MIN_PAUSE_SECONDS:
            pauses.append(Pause(float(left["core_end"]), left_out, source, output, across))
    return pauses


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "--:--.---"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes):02d}:{rest:06.3f}"


def write_report(
    path: Path,
    *,
    session: dict[str, Any],
    edits: Sequence[Edit],
    level: dict[str, Any],
    pauses: Sequence[Pause],
    untouched: bool,
    output_seconds: float,
) -> None:
    applied = [e for e in edits if e.accepted and e.action != "flag"]
    rejected = [e for e in edits if not e.accepted]
    flags = [e for e in edits if e.action == "flag"]
    plain = [p for p in pauses if not p.across_cut]
    moved = [p for p in plain if abs(p.change) > PAUSE_TOLERANCE_SECONDS]
    worst = max((abs(p.change) for p in plain), default=0.0)
    lines = [
        f"# sleepcut report: {Path(session['original']).name}",
        "",
        f"- Mode: {session['mode']}",
        f"- Original untouched (SHA-256 before = after): **{'yes' if untouched else 'NO'}**",
        f"- Edit length: {_clock(output_seconds)}",
        f"- Loudness: {level['lufs_after']:.1f} LUFS, true peak {level['true_peak_dbtp']:.1f} dBTP"
        + (" (stopped at the peak ceiling)" if level["ceiling_limited"] else ""),
        f"- Lines levelled: {level['lines_adjusted']} of {len(level['lines'])}",
        "",
        "## Edits",
        "",
        "| Type | Applied | Rejected |",
        "|---|---|---|",
    ]
    done, undone = Counter(e.type for e in applied), Counter(e.type for e in rejected)
    for kind in sorted(set(done) | set(undone)):
        lines.append(f"| {kind} | {done[kind]} | {undone[kind]} |")
    lines += [
        "",
        "Every edit, with times in the original and in the edit: `edits.csv`.",
        "",
        "## Pauses",
        "",
        f"- Pauses with no cut: {len(plain)}. Longest change: {worst * 1000:.0f} ms.",
        f"- Changed by more than {PAUSE_TOLERANCE_SECONDS * 1000:.0f} ms: {len(moved)}.",
    ]
    for pause in moved:
        lines.append(
            f"  - at {_clock(pause.source_at)} (edit {_clock(pause.output_at)}): "
            f"{pause.source_seconds:.3f} s became {pause.output_seconds:.3f} s"
        )
    cuts = [p for p in pauses if p.across_cut]
    lines += ["", f"- Pauses at a cut: {len(cuts)} (the gap is the narrator's own pause)."]
    for pause in cuts:
        lines.append(f"  - edit {_clock(pause.output_at)}: {pause.output_seconds:.3f} s")
    lines += ["", "## Flags (nothing was changed; listen)", ""]
    if flags:
        for edit in flags:
            lines.append(
                f"- [ ] {edit.edit_id} {edit.type} at {_clock(edit.source_start)} "
                f"(edit {_clock(edit.output_start)}): {edit.detail}"
            )
    else:
        lines.append("None.")
    lines += ["", "Lines to re-record: `rerecord.md`.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
