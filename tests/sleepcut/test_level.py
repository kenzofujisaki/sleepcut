"""Levelling: quiet lines come up, pauses stay put, splits are inaudible."""

from __future__ import annotations

import numpy as np
import pytest

from sleepcut.level import (
    CEILING_DBTP,
    TARGET_LUFS,
    level,
    split,
    true_peak_db,
)
from sleepcut.timeline import Item, place, render, source_to_output

RATE = 48_000


def _voice(duration: float, amplitude: float) -> np.ndarray:
    time = np.arange(int(duration * RATE)) / RATE
    tone = sum(np.sin(2 * np.pi * 150 * k * time) / k for k in range(1, 10))
    ramp = np.minimum(1.0, np.minimum(time, time[::-1]) / 0.02)
    return (amplitude * tone * ramp).astype(np.float32)


def _episode():
    rng = np.random.default_rng(1)
    audio = (3e-4 * rng.standard_normal(10 * RATE)).astype(np.float32)
    layout = [(1.0, 2.0, 0.05), (3.5, 4.5, 0.05), (6.0, 7.0, 0.02), (8.0, 9.0, 0.05)]
    words = []
    for number, (start, end, amplitude) in enumerate(layout):
        audio[int(start * RATE) : int(start * RATE) + int((end - start) * RATE)] += _voice(
            end - start, amplitude
        )
        words.append({"text": f"w{number}", "core_start": start, "core_end": end})
    items = place([Item("source", 0, len(audio), stands_for=(0, len(audio)))])
    return audio, words, items


def test_a_split_at_equal_gain_changes_nothing() -> None:
    audio, _, items = _episode()
    halves = place(split(list(items), int(5.0 * RATE), int(0.02 * RATE)))
    assert len(halves) == 2
    np.testing.assert_allclose(render(halves, audio)[:, 0], audio, atol=1e-7)
    assert source_to_output(halves, 7.0, RATE) == pytest.approx(7.0)


def test_the_quiet_line_comes_up_and_the_rest_stay() -> None:
    audio, words, items = _episode()
    leveled, report = level(items, audio, RATE, words=words)
    gains = [line.gain_db for line in report.lines]
    assert gains[0] == gains[1] == gains[3] == 0.0
    assert gains[2] == pytest.approx(6.0)  # 8 dB quieter, capped at +6
    assert report.lufs_after == pytest.approx(TARGET_LUFS, abs=0.3) or report.ceiling_limited
    assert report.true_peak_dbtp <= CEILING_DBTP + 0.05


def test_pauses_keep_their_length_and_level() -> None:
    audio, words, items = _episode()
    leveled, report = level(items, audio, RATE, words=words)
    out = render(leveled, audio)[:, 0]
    assert len(out) == len(audio)
    # The room noise either side of the boosted line differs only by the
    # one global gain: no +6 dB jump in the pause.
    g = 10 ** (report.global_gain_db / 20)
    for start, end in ((5.0, 5.8), (7.2, 7.9)):
        window = slice(int(start * RATE), int(end * RATE))
        ratio = np.sqrt(np.mean(out[window] ** 2)) / np.sqrt(np.mean(audio[window] ** 2))
        assert ratio == pytest.approx(g, rel=0.02)


def test_true_peak_is_measured_oversampled() -> None:
    # A full-scale sine at fs/4 phase-shifted peaks between samples.
    time = np.arange(RATE) / RATE
    sine = np.sin(2 * np.pi * (RATE / 4) * time + np.pi / 4).astype(np.float32)
    assert true_peak_db(sine) > 20 * np.log10(np.abs(sine).max()) + 2.0
