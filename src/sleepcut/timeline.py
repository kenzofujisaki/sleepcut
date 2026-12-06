"""Edits on the source timeline, and the item timeline that applies them.

VoiceCut's renderer writes ``final_boundary_plan.json``: the output as a list
of pieces (stretches of the source, and room-tone fills between them), plus
one *join* record for every place the source was interrupted.  sleepcut turns
that into a list of :class:`Edit` records that can each be accepted or
rejected on its own:

* every VoiceCut join is one edit: a ``retake`` (a cut that drops words) or a
  pause cleanup (``breath`` / ``cough`` / ``click`` / ``noise``: the pause keeps
  its length and its content becomes room tone);
* the stretch before the first kept word and after the last is a ``trim``;
* sleepcut's own detectors add *overlay* edits inside the kept audio: an
  in-word ``click`` repaired in place, or a sound VoiceCut left in a pause,
  replaced by room tone of the same length.

:func:`assemble` builds :class:`Item` records from the accepted edits only.
An item is a slice of a file placed on the output timeline, with fades, which
maps one-to-one onto a REAPER media item (position, length, take start offset,
fade lengths, volume).  Rejecting a join merges its two neighbouring source
pieces back into one continuous stretch of the original, so rejecting every
edit reproduces the source exactly.

Fades are linear (REAPER fade shape 0), so the WAV rendered here and the
REAPER timeline agree.  Every join sits in a quiet gap, where a linear
crossfade is inaudible.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from collections.abc import Iterable, Sequence

import numpy as np

AMBIENCE_CROSSFADE_SECONDS = 0.010  # voicecut.cut_render's value
OVERLAY_FADE_SECONDS = 0.004
BREATH_LABEL_PROBABILITY = 0.5

EDIT_TYPES = ("retake", "breath", "cough", "click", "noise", "trim", "misread", "level")


@dataclass
class Edit:
    edit_id: str
    type: str  # see EDIT_TYPES
    action: str  # cut | room_tone | declick | flag
    source_start: float  # seconds in the ORIGINAL recording
    source_end: float
    detail: str = ""
    join_index: int | None = None
    trim: str | None = None  # "head" | "tail" for trims
    accepted: bool = True
    repair_file: str | None = None  # declick: repaired audio for a window
    repair_start: float | None = None  # source second where repair_file begins
    output_start: float | None = None  # filled after assembly
    output_end: float | None = None

    @property
    def is_overlay(self) -> bool:
        return self.join_index is None and self.trim is None and self.action in {
            "room_tone",
            "declick",
        }


@dataclass
class Item:
    kind: str  # source | room_tone | repair
    file_offset: int  # samples into ``file`` (the source WAV when None)
    length: int
    fade_in: int = 0
    fade_out: int = 0
    file: str | None = None
    edit_id: str | None = None
    gain_db: float = 0.0
    position: int = 0  # output sample, set by place()
    # Source samples this item stands for (room tone and repairs replace
    # them).  Used to map edits and words onto the output timeline.
    stands_for: tuple[int, int] | None = None


# ---------------------------------------------------------------------------
# Edits


def _label_pause(
    start: float,
    end: float,
    *,
    breath: np.ndarray | None,
    breath_hop: float,
    labels: Sequence[tuple[float, float, str]] = (),
) -> tuple[str, str]:
    """Type and detail for a pause cleanup: detector labels, then Respiro."""

    best, overlap = None, 0.0
    for label_start, label_end, label in labels:
        shared = min(end, label_end) - max(start, label_start)
        if shared > overlap:
            best, overlap = label, shared
    if best is not None:
        return best, f"{best} detected"
    if breath is not None and end > start:
        lo, hi = int(start / breath_hop), max(int(end / breath_hop), int(start / breath_hop) + 1)
        window = breath[lo:hi]
        if window.size and float(window.max()) >= BREATH_LABEL_PROBABILITY:
            return "breath", f"breath p={float(window.max()):.2f}"
    return "noise", "non-speech sound in a pause"


def edits_from_boundary(
    boundary: dict[str, Any],
    *,
    breath: np.ndarray | None = None,
    labels: Sequence[tuple[float, float, str]] = (),
) -> list[Edit]:
    """One edit per VoiceCut join, plus the head and tail trims."""

    rate = int(boundary["source_sample_rate"])
    frames = int(boundary["source_frame_count"])
    words = boundary["words"]
    hop = float(boundary.get("breath_hop_seconds", 0.01))
    sources = [seg for seg in boundary["pieces"] if seg["kind"] == "source"]
    if not sources:
        raise ValueError("the boundary plan keeps no source audio")
    edits: list[Edit] = []

    def add(**fields: Any) -> None:
        edits.append(Edit(edit_id=f"E{len(edits) + 1:04d}", **fields))

    head = sources[0]["source_start_sample"]
    if head > 0:
        add(
            type="trim",
            action="cut",
            source_start=0.0,
            source_end=head / rate,
            detail="before the first kept word (session room tone, count-in)",
            trim="head",
        )
    for index, join in enumerate(boundary["joins"]):
        left, right = sources[index], sources[index + 1]
        start = left["source_end_sample"] / rate
        end = right["source_start_sample"] / rate
        if join.get("kind") == "cut" or not join.get("contiguous_in_source", True):
            first = int(join["left_word_id"]) + 1
            last = int(join["right_word_id"])
            dropped = " ".join(str(word["text"]) for word in words[first:last])
            add(
                type="retake",
                action="cut",
                source_start=start,
                source_end=end,
                detail=f"removed: {dropped}" if dropped else "removed take",
                join_index=index,
            )
        else:
            kind, detail = _label_pause(
                start, end, breath=breath, breath_hop=hop, labels=labels
            )
            add(
                type=kind,
                action="room_tone",
                source_start=start,
                source_end=end,
                detail=detail,
                join_index=index,
            )
    tail = sources[-1]["source_end_sample"]
    if tail < frames:
        add(
            type="trim",
            action="cut",
            source_start=tail / rate,
            source_end=frames / rate,
            detail="after the last kept word",
            trim="tail",
        )
    return edits


def renumber(edits: list[Edit]) -> list[Edit]:
    """Sort by source time and give stable ids E0001, E0002, ..."""

    ordered = sorted(edits, key=lambda edit: (edit.source_start, edit.source_end))
    return [replace(edit, edit_id=f"E{number:04d}") for number, edit in enumerate(ordered, 1)]


# ---------------------------------------------------------------------------
# Items


def _room_tone_items(
    ranges: Sequence[Sequence[int]],
    length: int,
    fade_in: int,
    fade_out: int,
    overlap: int,
    *,
    stands_for: tuple[int, int] | None,
    edit_id: str | None,
) -> list[Item]:
    """Chunks of recorded room tone that together fill ``length`` samples."""

    items: list[Item] = []
    total = 0
    for number, (start, end) in enumerate(ranges):
        chunk = int(end) - int(start)
        inner = overlap if number else 0
        if total - inner + chunk >= length or number == len(ranges) - 1:
            chunk = max(length - (total - inner), 1)
            items.append(
                Item("room_tone", int(start), chunk, inner, 0, stands_for=stands_for, edit_id=edit_id)
            )
            total = total - inner + chunk
            break
        items.append(
            Item("room_tone", int(start), chunk, inner, overlap, stands_for=stands_for, edit_id=edit_id)
        )
        total = total - inner + chunk
    if not items:
        raise ValueError("room tone requested with no recorded room tone")
    items[0].fade_in = fade_in
    items[-1].fade_out = fade_out
    return items


def assemble(boundary: dict[str, Any], edits: Sequence[Edit]) -> list[Item]:
    """Items that apply exactly the accepted edits."""

    rate = int(boundary["source_sample_rate"])
    frames = int(boundary["source_frame_count"])
    overlap = int(AMBIENCE_CROSSFADE_SECONDS * rate)
    rejected = {
        edit.join_index
        for edit in edits
        if edit.join_index is not None and not edit.accepted
    }
    join_edit = {edit.join_index: edit.edit_id for edit in edits if edit.join_index is not None}
    trims = {edit.trim: edit for edit in edits if edit.trim}
    keep_head = "head" in trims and not trims["head"].accepted
    keep_tail = "tail" in trims and not trims["tail"].accepted

    segments = [dict(seg) for seg in boundary["pieces"]]
    first_source = next(i for i, seg in enumerate(segments) if seg["kind"] == "source")
    last_source = max(i for i, seg in enumerate(segments) if seg["kind"] == "source")

    pieces: list[dict[str, Any]] = []
    for number, seg in enumerate(segments):
        lead = seg["kind"] != "source" and seg["join_index"] is None
        if lead and number < first_source and keep_head:
            continue
        if lead and number > last_source and keep_tail:
            continue
        if seg["kind"] != "source" and seg["join_index"] in rejected:
            continue
        if (
            seg["kind"] == "source"
            and pieces
            and pieces[-1]["kind"] == "source"
            and seg["source_interval_index"] - 1 in rejected
        ):
            # A rejected join: the two neighbours become one source stretch.
            pieces[-1]["source_end_sample"] = seg["source_end_sample"]
            pieces[-1]["fade_out_samples"] = seg["fade_out_samples"]
            continue
        pieces.append(seg)

    def owner(seg: dict[str, Any], seen_source: bool) -> str | None:
        if seg["join_index"] is not None:
            return join_edit.get(seg["join_index"])
        trim = trims.get("tail" if seen_source else "head")
        return trim.edit_id if trim else None

    items: list[Item] = []
    for seg in pieces:
        if seg["kind"] == "source":
            start, end = seg["source_start_sample"], seg["source_end_sample"]
            items.append(
                Item(
                    "source",
                    start,
                    end - start,
                    seg["fade_in_samples"],
                    seg["fade_out_samples"],
                    stands_for=(start, end),
                )
            )
        else:
            length = seg["output_end_sample"] - seg["output_start_sample"]
            items.extend(
                _room_tone_items(
                    seg["ambience_source_ranges"],
                    length,
                    seg["fade_in_samples"],
                    seg["fade_out_samples"],
                    overlap,
                    stands_for=None,
                    edit_id=owner(seg, any(i.kind == "source" for i in items)),
                )
            )
    if keep_head and items[0].kind == "source":
        items[0].length += items[0].file_offset
        items[0].stands_for = (0, items[0].stands_for[1])
        items[0].file_offset = 0
        items[0].fade_in = 0
    if keep_tail and items[-1].kind == "source":
        items[-1].length = frames - items[-1].file_offset
        items[-1].stands_for = (items[-1].stands_for[0], frames)
        items[-1].fade_out = 0

    bank = room_tone_ranges(boundary)
    for edit in sorted(
        (edit for edit in edits if edit.accepted and edit.is_overlay),
        key=lambda edit: edit.source_start,
    ):
        items = _apply_overlay(items, edit, rate=rate, bank=bank)
    return place(items)


def room_tone_ranges(boundary: dict[str, Any]) -> list[tuple[int, int]]:
    """Recorded room tone VoiceCut already chose, longest first."""

    ranges = {
        (int(start), int(end))
        for seg in boundary["pieces"]
        for start, end in seg.get("ambience_source_ranges") or []
    }
    return sorted(ranges, key=lambda run: run[0] - run[1])


def _apply_overlay(
    items: list[Item], edit: Edit, *, rate: int, bank: Sequence[tuple[int, int]]
) -> list[Item]:
    """Replace source samples [start, end) inside one source item.

    Layout keeps every sample in place: left = [a, s + f), overlay = [s, e + f),
    right = [e, b), with s = start - f.  The crossfades sit in [s, s + f) and
    [e, e + f); the replaced span itself is fully covered.
    """

    fade = int(OVERLAY_FADE_SECONDS * rate)
    start = int(round(edit.source_start * rate))
    end = int(round(edit.source_end * rate))
    s = start - fade
    for index, item in enumerate(items):
        if item.kind != "source":
            continue
        a, b = item.file_offset, item.file_offset + item.length
        if not (a + item.fade_in + fade <= s and end + fade <= b - item.fade_out):
            continue
        if edit.action == "declick":
            if edit.repair_file is None or edit.repair_start is None:
                raise ValueError(f"{edit.edit_id} has no repaired audio")
            window_start = int(round(edit.repair_start * rate))
            overlay = [
                Item(
                    "repair",
                    s - window_start,
                    end + fade - s,
                    fade,
                    fade,
                    file=edit.repair_file,
                    edit_id=edit.edit_id,
                    stands_for=(s, end + fade),
                )
            ]
        else:
            overlay = _room_tone_items(
                _cover(bank, end + fade - s, rate),
                end + fade - s,
                fade,
                fade,
                int(AMBIENCE_CROSSFADE_SECONDS * rate),
                stands_for=(s, end + fade),
                edit_id=edit.edit_id,
            )
        left = replace(item, length=s + fade - a, fade_out=fade, stands_for=(a, s + fade))
        right = replace(
            item,
            file_offset=end,
            length=b - end,
            fade_in=fade,
            stands_for=(end, b),
        )
        return items[:index] + [left, *overlay, right] + items[index + 1 :]
    return items  # not inside kept audio (already cut): nothing to do


def _cover(bank: Sequence[tuple[int, int]], length: int, rate: int) -> list[tuple[int, int]]:
    if not bank:
        raise ValueError("no recorded room tone to fill with")
    overlap = int(AMBIENCE_CROSSFADE_SECONDS * rate)
    for start, end in bank:
        if end - start >= length:
            middle = start + (end - start - length) // 2
            return [(middle, middle + length)]
    ranges, total, index = [], 0, 0
    while total < length:
        ranges.append(bank[index % len(bank)])
        total += bank[index % len(bank)][1] - bank[index % len(bank)][0] - (overlap if index else 0)
        index += 1
    return ranges


def place(items: list[Item]) -> list[Item]:
    """Output positions: neighbours overlap by their shared fade."""

    cursor = 0
    for index, item in enumerate(items):
        if index:
            overlap = min(items[index - 1].fade_out, item.fade_in)
            items[index - 1].fade_out = overlap
            item.fade_in = overlap
            cursor -= overlap
        item.position = cursor
        cursor += item.length
    return items


def output_length(items: Sequence[Item]) -> int:
    return items[-1].position + items[-1].length if items else 0


def source_to_output(items: Sequence[Item], source_seconds: float, rate: int) -> float | None:
    """Where a source moment lands in the edit, or None when it was cut."""

    sample = int(round(source_seconds * rate))
    for item in items:
        if item.stands_for and item.stands_for[0] <= sample < item.stands_for[1]:
            # A source item plays its own samples: its first sample is
            # file_offset.  A fill plays other audio in place of stands_for.
            origin = item.file_offset if item.kind == "source" else item.stands_for[0]
            return (item.position + (sample - origin)) / rate
    return None


def map_edits(items: Sequence[Item], edits: Iterable[Edit], rate: int) -> None:
    """Fill each edit's output position (cuts: where the join landed)."""

    for edit in edits:
        owned = [item for item in items if item.edit_id == edit.edit_id]
        if owned:
            edit.output_start = owned[0].position / rate
            edit.output_end = (owned[-1].position + owned[-1].length) / rate
            continue
        start = source_to_output(items, edit.source_start, rate)
        end = source_to_output(items, edit.source_end - 1 / rate, rate)
        if start is not None and end is not None and end >= start:
            edit.output_start, edit.output_end = start, end  # kept audio (a flag)
            continue
        before = source_to_output(items, max(edit.source_start - 1 / rate, 0), rate)
        edit.output_start = edit.output_end = before  # a cut: where the join landed


# ---------------------------------------------------------------------------
# Rendering


def _ramp(length: int) -> np.ndarray:
    """Linear fade-in; with its mirror it sums to exactly 1 at every sample."""

    return ((np.arange(length) + 0.5) / length).astype(np.float32)


def render(
    items: Sequence[Item],
    source: np.ndarray,
    *,
    files: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Overlap-add every item with linear fades and its gain."""

    files = files or {}
    if source.ndim == 1:
        source = source[:, None]
    output = np.zeros((output_length(items), source.shape[1]), np.float32)
    for item in items:
        audio = source if item.file is None else files[item.file]
        if audio.ndim == 1:
            audio = audio[:, None]
        chunk = audio[item.file_offset : item.file_offset + item.length].astype(np.float32).copy()
        if len(chunk) != item.length:
            raise ValueError(f"item reads past the end of {item.file or 'the source'}")
        if item.fade_in:
            chunk[: item.fade_in] *= _ramp(item.fade_in)[:, None]
        if item.fade_out:
            chunk[-item.fade_out :] *= (1.0 - _ramp(item.fade_out))[:, None]
        if item.gain_db:
            chunk *= np.float32(10 ** (item.gain_db / 20))
        output[item.position : item.position + item.length] += chunk
    return output


# ---------------------------------------------------------------------------
# The edit list file

EDIT_LIST_FIELDS = (
    "edit_id",
    "type",
    "action",
    "accepted",
    "source_start",
    "source_end",
    "output_start",
    "output_end",
    "detail",
)


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    hours, rest = divmod(seconds, 3600)
    minutes, rest = divmod(rest, 60)
    return f"{int(hours):d}:{int(minutes):02d}:{rest:06.3f}"


def write_edit_list(path: Path, edits: Sequence[Edit]) -> None:
    """One row per edit: when, what, what was done; enough to audit or undo."""

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EDIT_LIST_FIELDS)
        writer.writeheader()
        for edit in edits:
            writer.writerow(
                {
                    "edit_id": edit.edit_id,
                    "type": edit.type,
                    "action": edit.action if edit.accepted else "none (rejected)",
                    "accepted": "yes" if edit.accepted else "no",
                    "source_start": _clock(edit.source_start),
                    "source_end": _clock(edit.source_end),
                    "output_start": _clock(edit.output_start),
                    "output_end": _clock(edit.output_end),
                    "detail": edit.detail,
                }
            )


def edits_to_json(edits: Sequence[Edit]) -> list[dict[str, Any]]:
    return [asdict(edit) for edit in edits]


def edits_from_json(rows: Sequence[dict[str, Any]]) -> list[Edit]:
    return [Edit(**row) for row in rows]
