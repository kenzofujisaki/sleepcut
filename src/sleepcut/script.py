"""Compare the kept narration against the script the narrator read from.

Two jobs:

1. ``script_system_instruction`` puts the script into the planner's system
   instruction, so the planner can prefer the take that matches the page.  The
   planner only ever selects transcript ranges, so it cannot invent a take that
   was never spoken; a line with no clean take stays out and is listed here.
2. ``check_against_script`` aligns the kept words with the script words and
   reports three kinds of difference, each with source timestamps:

   * ``misread``: the narrator said different words where the script has words
     (it may also be a transcription error, so it is a "listen here" flag);
   * ``skipped``: script words with no kept counterpart (re-record these);
   * ``ad_lib``: kept words the script does not contain.

Tokens are compared lowercased with punctuation stripped.  Known limit: a
number written as digits on one side and as words on the other ("10" / "ten")
counts as a misread.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Sequence

TOKEN = re.compile(r"[\w']+", re.UNICODE)
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n\s*\n")

SCRIPT_RULES = """
THE SCRIPT
The narrator read from the script below. Use it to choose takes:
- When a line was read more than once, keep the take whose words match the
  script best. If two takes match equally, keep the later one.
- A take that departs from the script (a misread word, an added aside) is
  still kept if it is the only take of that line. Never drop a line just
  because it differs from the script, and never try to repair it: you can only
  select words that were actually spoken.
- Words the narrator said that are not in the script (asides such as "let me
  try that again", "sorry", "okay") are not narration: leave them out.
- If a script line has no take at all, there is nothing to keep for it. It is
  reported separately for re-recording.

<script>
{script}
</script>
""".strip()


def load_script(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"the script {path} is empty")
    return text


def script_system_instruction(base: str, script: str) -> str:
    return base + "\n\n" + SCRIPT_RULES.format(script=script.strip())


def tokens(text: str) -> list[str]:
    return [match.group(0).lower().strip("'") for match in TOKEN.finditer(text)]


@dataclass(frozen=True)
class KeptWord:
    text: str
    start: float
    end: float


@dataclass
class Difference:
    kind: str  # misread | skipped | ad_lib
    script_text: str
    spoken_text: str
    start: float | None
    end: float | None
    script_sentence: str = ""


@dataclass
class ScriptCheck:
    script_words: int
    kept_words: int
    matched_words: int
    differences: list[Difference] = field(default_factory=list)

    @property
    def match_ratio(self) -> float:
        return self.matched_words / self.script_words if self.script_words else 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "script_words": self.script_words,
            "kept_words": self.kept_words,
            "matched_words": self.matched_words,
            "match_ratio": round(self.match_ratio, 4),
            "differences": [asdict(item) for item in self.differences],
        }


def _script_index(script: str) -> tuple[list[str], list[str], list[int]]:
    """Script tokens, script sentences, and the sentence of every token."""

    sentences = [part.strip() for part in SENTENCE_END.split(script) if part.strip()]
    words: list[str] = []
    sentence_of: list[int] = []
    for number, sentence in enumerate(sentences):
        for token in tokens(sentence):
            words.append(token)
            sentence_of.append(number)
    return words, sentences, sentence_of


def kept_words_from_plan(plan: dict[str, Any]) -> list[KeptWord]:
    """The kept transcript words of a VoiceCut ``take_plan.json``, in order."""

    words = plan["words"]
    kept: list[KeptWord] = []
    for item in plan["items"]:
        for word in words[int(item["first_id"]) : int(item["last_id"]) + 1]:
            for token in tokens(str(word["text"])):
                kept.append(KeptWord(token, float(word["start"]), float(word["end"])))
    return kept


MISREAD_MAX_WORDS = 4


def _is_misread(script_count: int, spoken_count: int) -> bool:
    """A swap of a few words for a similar number of words."""

    return (
        max(script_count, spoken_count) <= MISREAD_MAX_WORDS
        and abs(script_count - spoken_count) <= 2
    )


def check_against_script(script: str, kept: Sequence[KeptWord]) -> ScriptCheck:
    script_words, sentences, sentence_of = _script_index(script)
    spoken = [word.text for word in kept]
    matcher = difflib.SequenceMatcher(a=script_words, b=spoken, autojunk=False)
    check = ScriptCheck(
        script_words=len(script_words), kept_words=len(kept), matched_words=0
    )

    def sentence_text(first: int, last: int) -> str:
        if not script_words:
            return ""
        first = min(first, len(sentence_of) - 1)
        last = min(max(last, first), len(sentence_of) - 1)
        numbers = range(sentence_of[first], sentence_of[last] + 1)
        return " ".join(sentences[number] for number in numbers)

    def anchor(index: int) -> tuple[float | None, float | None]:
        """Where a skip sits: between the kept words around it."""

        before = kept[index - 1].end if 0 < index <= len(kept) else None
        after = kept[index].start if index < len(kept) else None
        return before, after

    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag == "equal":
            check.matched_words += a1 - a0
            continue
        script_part = " ".join(script_words[a0:a1])
        spoken_part = " ".join(spoken[b0:b1])
        if tag == "delete":
            start, end = anchor(b0)
            check.differences.append(
                Difference(
                    "skipped", script_part, "", start, end, sentence_text(a0, a1 - 1)
                )
            )
        elif tag == "insert":
            check.differences.append(
                Difference(
                    "ad_lib",
                    "",
                    spoken_part,
                    kept[b0].start,
                    kept[b1 - 1].end,
                    sentence_text(max(a0 - 1, 0), max(a0 - 1, 0)),
                )
            )
        elif not _is_misread(a1 - a0, b1 - b0):
            # A long or lopsided swap is a skipped passage plus an aside, not
            # one misread ("oh sorry" in place of a whole skipped line).
            start, end = anchor(b0)
            check.differences.append(
                Difference(
                    "skipped", script_part, "", start, end, sentence_text(a0, a1 - 1)
                )
            )
            check.differences.append(
                Difference(
                    "ad_lib",
                    "",
                    spoken_part,
                    kept[b0].start,
                    kept[b1 - 1].end,
                    sentence_text(a0, a1 - 1),
                )
            )
        else:  # a short replace: the narrator said other words
            check.differences.append(
                Difference(
                    "misread",
                    script_part,
                    spoken_part,
                    kept[b0].start,
                    kept[b1 - 1].end,
                    sentence_text(a0, a1 - 1),
                )
            )
    return check


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "--:--.-"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes):02d}:{rest:04.1f}"


def rerecord_markdown(check: ScriptCheck, *, source_name: str) -> str:
    skipped = [item for item in check.differences if item.kind == "skipped"]
    misread = [item for item in check.differences if item.kind == "misread"]
    ad_libs = [item for item in check.differences if item.kind == "ad_lib"]
    lines = [
        f"# Re-record list: {source_name}",
        "",
        f"Script match: {check.matched_words} of {check.script_words} script words "
        f"({check.match_ratio:.1%}).",
        "Times are positions in the ORIGINAL recording.",
        "",
        "## Skipped (no take exists; re-record these)",
        "",
    ]
    if skipped:
        seen: set[str] = set()
        for item in skipped:
            if item.script_sentence in seen:
                continue
            seen.add(item.script_sentence)
            lines.append(
                f"- [ ] after {_clock(item.start)}: \"{item.script_sentence}\" "
                f"(missing: {item.script_text})"
            )
    else:
        lines.append("None.")
    lines += ["", "## Possible misreads (listen; the take was kept)", ""]
    if misread:
        for item in misread:
            lines.append(
                f"- [ ] {_clock(item.start)}: said \"{item.spoken_text}\", "
                f"script has \"{item.script_text}\""
            )
    else:
        lines.append("None.")
    lines += ["", "## Ad-libs still in the edit (not in the script)", ""]
    if ad_libs:
        for item in ad_libs:
            lines.append(f"- [ ] {_clock(item.start)}: \"{item.spoken_text}\"")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_script_reports(
    plan_path: Path, script_path: Path, output_dir: Path
) -> ScriptCheck:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    script = load_script(script_path)
    check = check_against_script(script, kept_words_from_plan(plan))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "script_check.json").write_text(
        json.dumps(check.to_json(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "rerecord.md").write_text(
        rerecord_markdown(check, source_name=Path(str(plan.get("audio") or plan_path)).name),
        encoding="utf-8",
    )
    return check
