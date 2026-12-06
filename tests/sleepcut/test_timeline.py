"""sleepcut timeline: edits from a real VoiceCut boundary plan, applied in any subset."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sleepcut.sounds import detect_sounds
from sleepcut.timeline import (
    Edit,
    assemble,
    edits_from_boundary,
    map_edits,
    output_length,
    render,
    renumber,
    source_to_output,
    write_edit_list,
)

RATE = 16_000


def _cough_edits(audio, boundary) -> list[Edit]:
    sounds = detect_sounds(
        audio, RATE, words=boundary["words"], speech_db=boundary["signal"]["speech_db"]
    )
    return [
        Edit(
            edit_id="S",
            type=sound.kind,
            action=sound.action,
            source_start=sound.start,
            source_end=sound.end,
            detail=f"flatness {sound.flatness:.2f}",
        )
        for sound in sounds
    ]


def test_edits_cover_the_trims_and_the_retake(rendered) -> None:
    _audio, boundary, _ = rendered
    edits = edits_from_boundary(boundary)
    kinds = [edit.type for edit in edits]
    assert kinds[0] == "trim" and kinds[-1] == "trim"
    retake = next(edit for edit in edits if edit.type == "retake")
    assert "bad" in retake.detail


def test_the_cough_is_found_between_words_and_nothing_else(rendered) -> None:
    audio, boundary, _ = rendered
    coughs = _cough_edits(audio, boundary)
    # The planted cough (7.20-7.45) and nothing in the tonal words.
    assert len([c for c in coughs if c.source_end > 3.0]) >= 1
    cough = next(c for c in coughs if c.source_start < 7.3 < c.source_end)
    assert cough.type == "cough" and cough.action == "room_tone"
    assert cough.source_start >= 6.70 and cough.source_end <= 7.90
    assert all(not (3.0 <= c.source_start <= 11.0) or c is cough for c in coughs)


def test_the_cough_becomes_room_tone_and_the_pause_keeps_its_length(rendered) -> None:
    audio, boundary, _ = rendered
    base = edits_from_boundary(boundary)
    edits = renumber(base + _cough_edits(audio, boundary))
    before, after = assemble(boundary, base), assemble(boundary, edits)
    assert output_length(after) == output_length(before)
    out = render(after, audio)
    where = int(source_to_output(after, 7.20, RATE) * RATE)
    assert np.abs(out[where : where + int(0.25 * RATE), 0]).max() < 0.002


def test_accepting_everything_matches_voicecuts_length(rendered) -> None:
    audio, boundary, manifest = rendered
    items = assemble(boundary, edits_from_boundary(boundary))
    assert output_length(items) == manifest["frame_count"]
    out = render(items, audio)
    voicecut, _ = sf.read(manifest["final_cut_wav"], dtype="float32")
    # Inside source items (away from fades) the audio is the same samples.
    for item in items:
        if item.kind == "source" and item.length > 2000:
            middle = slice(item.position + 800, item.position + item.length - 800)
            np.testing.assert_array_equal(out[middle, 0], voicecut[middle])


def test_rejecting_everything_returns_the_original_bit_for_bit(rendered) -> None:
    audio, boundary, _ = rendered
    edits = [replace(edit, accepted=False) for edit in edits_from_boundary(boundary)]
    out = render(assemble(boundary, edits), audio)
    assert out.shape[0] == len(audio)
    np.testing.assert_array_equal(out[:, 0], audio)


def test_rejecting_only_the_retake_keeps_it(rendered) -> None:
    audio, boundary, _ = rendered
    edits = [
        replace(edit, accepted=edit.type != "retake")
        for edit in edits_from_boundary(boundary)
    ]
    items = assemble(boundary, edits)
    # "bad" (9.00-9.30) is back in the edit; the other edits still apply.
    assert source_to_output(items, 9.15, RATE) is not None
    assert source_to_output(items, 1.0, RATE) is None  # head trim


def test_pause_lengths_survive_in_the_edit(rendered) -> None:
    audio, boundary, _ = rendered
    items = assemble(boundary, edits_from_boundary(boundary))

    def gap(left_end: float, right_start: float) -> float:
        return source_to_output(items, right_start, RATE) - source_to_output(
            items, left_end - 1 / RATE, RATE
        )

    # The deliberate 2.3 s pause after "rain." and the cough-filled 1.2 s
    # pause after "river," keep their recorded lengths.
    assert gap(3.70, 6.00) == pytest.approx(2.30, abs=0.010)
    assert gap(6.70, 7.90) == pytest.approx(1.20, abs=0.010)


def test_an_overlay_replaces_a_span_without_moving_anything(rendered) -> None:
    audio, boundary, _ = rendered
    edits = edits_from_boundary(boundary)
    click = Edit(
        edit_id="X",
        type="click",
        action="room_tone",
        source_start=4.500,
        source_end=4.520,
        detail="click in a pause",
    )
    audio = audio.copy()
    audio[int(4.505 * RATE) : int(4.507 * RATE)] = 0.5  # the click
    edits = renumber(edits + [click])
    before = assemble(boundary, [e for e in edits if e.type != "click"])
    after = assemble(boundary, edits)
    assert output_length(after) == output_length(before)
    out = render(after, audio)
    where = int(source_to_output(after, 4.505, RATE) * RATE)
    assert np.abs(out[where - 40 : where + 80, 0]).max() < 0.01
    # Outside the overlay and its fades, nothing changed.
    reference = render(before, audio)
    far = int(source_to_output(after, 5.5, RATE) * RATE)
    np.testing.assert_array_equal(out[far : far + 1000], reference[far : far + 1000])


def test_the_edit_list_has_one_row_per_edit(rendered, tmp_path: Path) -> None:
    _audio, boundary, _ = rendered
    edits = edits_from_boundary(boundary)
    items = assemble(boundary, edits)
    map_edits(items, edits, RATE)
    path = tmp_path / "edits.csv"
    write_edit_list(path, edits)
    rows = list(csv.DictReader(path.open()))
    assert [row["edit_id"] for row in rows] == [edit.edit_id for edit in edits]
    assert {"edit_id", "type", "action", "source_start", "output_start"} <= set(rows[0])
    assert all(row["source_start"] for row in rows)
