"""sleepcut script comparison: misreads, skipped lines and ad-libs."""

from __future__ import annotations

import json
from pathlib import Path

from sleepcut.script import (
    KeptWord,
    check_against_script,
    rerecord_markdown,
    script_system_instruction,
    write_script_reports,
)

SCRIPT = (
    "The river moves slowly through the valley.\n\n"
    "Soft rain begins to fall on the old stone bridge.\n\n"
    "Far away, an owl calls once and then is quiet."
)


def _kept(text: str, start: float = 1.0) -> list[KeptWord]:
    words = []
    for index, word in enumerate(text.split()):
        words.append(KeptWord(word.lower().strip(".,"), start + index, start + index + 0.5))
    return words


def test_a_perfect_read_has_no_differences() -> None:
    check = check_against_script(SCRIPT, _kept(SCRIPT.replace("\n", " ")))
    assert check.differences == []
    assert check.match_ratio == 1.0


def test_misread_skip_and_ad_lib_are_each_flagged_with_times() -> None:
    spoken = (
        "The river flows slowly through the valley. "  # misread: moves -> flows
        "oh sorry "  # ad-lib
        "Far away, an owl calls once and then is quiet."  # line 2 skipped
    )
    check = check_against_script(SCRIPT, _kept(spoken))
    kinds = {item.kind: item for item in check.differences}
    assert set(kinds) == {"misread", "skipped", "ad_lib"}
    assert kinds["ad_lib"].spoken_text == "oh sorry"
    misread = kinds["misread"]
    assert misread.script_text == "moves" and misread.spoken_text == "flows"
    assert misread.start == 3.0
    skipped = [item for item in check.differences if item.kind == "skipped"]
    assert any("Soft rain begins" in item.script_sentence for item in skipped)
    report = rerecord_markdown(check, source_name="test.wav")
    assert "Soft rain begins to fall on the old stone bridge." in report
    assert "said \"flows\"" in report


def test_the_script_rides_in_the_system_instruction() -> None:
    instruction = script_system_instruction("BASE", SCRIPT)
    assert instruction.startswith("BASE")
    assert "<script>" in instruction and "old stone bridge" in instruction


def test_reports_are_written_from_a_take_plan(tmp_path: Path) -> None:
    words = [
        {"id": i, "text": w, "start": float(i), "end": i + 0.5}
        for i, w in enumerate("The river moves slowly through the valley.".split())
    ]
    plan = tmp_path / "take_plan.json"
    plan.write_text(
        json.dumps(
            {
                "audio": "/x/episode.wav",
                "words": words,
                "items": [{"first_id": 0, "last_id": len(words) - 1}],
            }
        ),
        encoding="utf-8",
    )
    script = tmp_path / "script.txt"
    script.write_text(SCRIPT, encoding="utf-8")
    check = write_script_reports(plan, script, tmp_path)
    assert check.matched_words == 7
    assert (tmp_path / "rerecord.md").read_text().count("- [ ]") >= 1
    assert json.loads((tmp_path / "script_check.json").read_text())["script_words"] > 7
