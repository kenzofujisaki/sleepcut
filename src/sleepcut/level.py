"""Gentle levelling for sleep narration: even lines, then one overall gain.

Order (Kevin's rule): raw, then cleanup, then this.  No compression, no
limiter, no EQ: gain changes only.

1. Lines.  Kept words are grouped into lines wherever the narrator paused for
   at least ``LINE_GAP_SECONDS``.  Each line's speech level is the RMS of its
   voiced frames (frames within 20 dB of its loudest frame).  A line further
   than ``DEADBAND_DB`` from the median line gets moved toward it, by at most
   ``MAX_LINE_GAIN_DB``.  The gain covers the line plus ``MARGIN_SECONDS`` of
   quiet on each side and changes over a ``SPLIT_FADE_SECONDS`` linear
   crossfade inside that quiet, so a word never changes level mid-word.
2. Overall.  One gain on everything brings integrated loudness (ITU-R
   BS.1770 via pyloudnorm) to ``TARGET_LUFS``.  If that would push the true
   peak (4x oversampled) above ``CEILING_DBTP``, the gain stops at the ceiling
   and the report says how far short of the target it landed.  Nothing is
   limited or clipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any
from collections.abc import Sequence

import numpy as np
import pyloudnorm
from scipy.signal import resample_poly

from .timeline import Edit, Item, place, render, source_to_output

TARGET_LUFS = -23.0
CEILING_DBTP = -3.0
MAX_LINE_GAIN_DB = 6.0
DEADBAND_DB = 1.0
LINE_GAP_SECONDS = 0.6
MARGIN_SECONDS = 0.050
SPLIT_FADE_SECONDS = 0.020
FRAME_SECONDS = 0.020
VOICED_WITHIN_DB = 20.0


@dataclass
class Line:
    start: float  # source seconds, first word core start
    end: float  # last word core end
    text: str
    level_db: float = 0.0
    gain_db: float = 0.0


@dataclass
class LevelReport:
    lines: list[Line] = field(default_factory=list)
    median_line_db: float = 0.0
    lufs_before: float = 0.0
    global_gain_db: float = 0.0
    lufs_after: float = 0.0
    true_peak_dbtp: float = 0.0
    ceiling_limited: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "target_lufs": TARGET_LUFS,
            "ceiling_dbtp": CEILING_DBTP,
            "median_line_db": round(self.median_line_db, 2),
            "lufs_before": round(self.lufs_before, 2),
            "global_gain_db": round(self.global_gain_db, 2),
            "lufs_after": round(self.lufs_after, 2),
            "true_peak_dbtp": round(self.true_peak_dbtp, 2),
            "ceiling_limited": self.ceiling_limited,
            "lines_adjusted": sum(1 for line in self.lines if line.gain_db),
            "lines": [
                {
                    "start": round(line.start, 3),
                    "end": round(line.end, 3),
                    "level_db": round(line.level_db, 2),
                    "gain_db": round(line.gain_db, 2),
                    "text": line.text,
                }
                for line in self.lines
            ],
        }


def _speech_db(mono: np.ndarray, rate: int, start: float, end: float) -> float:
    size = max(int(FRAME_SECONDS * rate), 1)
    chunk = mono[int(start * rate) : int(end * rate)].astype(np.float64)
    count = len(chunk) // size
    if count == 0:
        return -120.0
    frames = chunk[: count * size].reshape(count, size)
    db = 10 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))
    voiced = db[db >= db.max() - VOICED_WITHIN_DB]
    return float(10 * np.log10(np.mean(10 ** (voiced / 10))))


def find_lines(
    words: Sequence[dict[str, Any]], items: Sequence[Item], rate: int
) -> list[Line]:
    """Kept words (those that reach the output), grouped at long pauses."""

    lines: list[Line] = []
    for word in words:
        start, end = float(word["core_start"]), float(word["core_end"])
        if source_to_output(items, (start + end) / 2, rate) is None:
            continue
        if lines and start - lines[-1].end < LINE_GAP_SECONDS:
            lines[-1].end = end
            lines[-1].text += " " + str(word["text"])
        else:
            lines.append(Line(start, end, str(word["text"])))
    return lines


def line_gains(lines: list[Line], mono: np.ndarray, rate: int) -> float:
    """Set each line's level and gain; returns the median line level."""

    for line in lines:
        line.level_db = _speech_db(mono, rate, line.start, line.end)
    if not lines:
        return 0.0
    median = float(np.median([line.level_db for line in lines]))
    for line in lines:
        gain = float(np.clip(median - line.level_db, -MAX_LINE_GAIN_DB, MAX_LINE_GAIN_DB))
        line.gain_db = gain if abs(gain) >= DEADBAND_DB else 0.0
    return median


def split(items: list[Item], sample: int, fade: int) -> list[Item]:
    """Split the source item holding source ``sample`` with a crossfade.

    Left keeps [a, sample + fade/2), right starts at sample - fade/2; after
    ``place`` they overlap by ``fade``, so at equal gain the sum is the
    unsplit audio.
    """

    half = fade // 2
    fade = half * 2
    for index, item in enumerate(items):
        if item.kind != "source" or item.stands_for is None:
            continue
        a, b = item.file_offset, item.file_offset + item.length
        if not (a + item.fade_in + fade <= sample <= b - item.fade_out - fade):
            continue
        left = replace(item, length=sample + half - a, fade_out=fade, stands_for=(a, sample))
        right = replace(
            item,
            file_offset=sample - half,
            length=b - (sample - half),
            fade_in=fade,
            stands_for=(sample, b),
        )
        return items[:index] + [left, right] + items[index + 1 :]
    return items  # the boundary is not in a source item: an existing join holds it


def apply_line_gains(items: list[Item], lines: Sequence[Line], rate: int) -> list[Item]:
    fade = int(SPLIT_FADE_SECONDS * rate)
    margin = MARGIN_SECONDS
    for line in lines:
        if not line.gain_db:
            continue
        first = int(round((line.start - margin) * rate))
        last = int(round((line.end + margin) * rate))
        items = split(split(list(items), first, fade), last, fade)
        for item in items:
            if (
                item.kind == "source"
                and item.stands_for
                and first <= (item.stands_for[0] + item.stands_for[1]) // 2 < last
                and item.stands_for[0] >= first - fade
                and item.stands_for[1] <= last + fade
            ):
                item.gain_db += line.gain_db
    return place(items)


def true_peak_db(audio: np.ndarray) -> float:
    upsampled = resample_poly(audio, 4, 1, axis=0)
    return float(20 * np.log10(max(np.abs(upsampled).max(), 1e-12)))


def level(
    items: list[Item],
    source: np.ndarray,
    rate: int,
    *,
    words: Sequence[dict[str, Any]],
    files: dict[str, np.ndarray] | None = None,
) -> tuple[list[Item], LevelReport]:
    mono = source.mean(axis=1) if source.ndim == 2 else source
    report = LevelReport()
    report.lines = find_lines(words, items, rate)
    report.median_line_db = line_gains(report.lines, mono, rate)
    items = apply_line_gains(items, report.lines, rate)
    meter = pyloudnorm.Meter(rate)
    rendered = render(items, source, files=files)
    report.lufs_before = float(meter.integrated_loudness(rendered))
    gain = TARGET_LUFS - report.lufs_before
    peak = true_peak_db(rendered)
    if peak + gain > CEILING_DBTP:
        gain = CEILING_DBTP - peak
        report.ceiling_limited = True
    report.global_gain_db = gain
    for item in items:
        item.gain_db += gain
    final = render(items, source, files=files)
    report.lufs_after = float(meter.integrated_loudness(final))
    report.true_peak_dbtp = true_peak_db(final)
    return items, report


def level_edits(report: LevelReport, start_number: int = 1) -> list[Edit]:
    """One audit row per adjusted line (applied automatically, listed for undo)."""

    return [
        Edit(
            edit_id=f"L{number:04d}",
            type="level",
            action="gain",
            source_start=line.start,
            source_end=line.end,
            detail=f"{line.gain_db:+.1f} dB (line {line.level_db:.1f} dB vs median "
            f"{report.median_line_db:.1f} dB)",
        )
        for number, line in enumerate(
            (line for line in report.lines if line.gain_db), start_number
        )
    ]
