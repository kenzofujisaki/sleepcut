"""Click detection and in-place repair."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from sleepcut.clicks import detect_clicks, interpolate, write_repair

RATE = 48_000


def _voice(duration: float) -> np.ndarray:
    """A vowel-like tone: harmonics of 140 Hz, gently swelling."""

    time = np.arange(int(duration * RATE)) / RATE
    tone = sum(np.sin(2 * np.pi * 140 * k * time) / k for k in range(1, 12))
    return (0.08 * tone * np.hanning(len(time))).astype(np.float32)


def _scene():
    rng = np.random.default_rng(3)
    audio = (1e-4 * rng.standard_normal(3 * RATE)).astype(np.float32)
    word = _voice(0.8)
    audio[RATE : RATE + len(word)] += word  # a word at 1.0-1.8 s
    clean = audio.copy()
    for at in (1.40, 2.40):  # one click in the word, one in the pause after
        sample = int(at * RATE)
        audio[sample : sample + 48] += 0.3 * np.hanning(48) * np.sign(rng.standard_normal(48))
    words = [{"text": "sleep", "core_start": 1.0, "core_end": 1.8}]
    return audio, clean, words


def test_both_clicks_are_found_and_placed() -> None:
    audio, _, words = _scene()
    clicks = detect_clicks(audio, RATE, words=words, noise_floor_db=-80.0)
    assert len(clicks) == 2
    in_word, in_pause = sorted(clicks, key=lambda c: c.start)
    assert in_word.in_word and 1.395 < in_word.start < 1.405
    assert not in_pause.in_word and 2.395 < in_pause.start < 2.405


def test_a_clean_voice_has_no_clicks() -> None:
    _, clean, words = _scene()
    assert detect_clicks(clean, RATE, words=words, noise_floor_db=-80.0) == []


def test_repair_removes_the_click_and_keeps_the_voice(tmp_path: Path) -> None:
    audio, clean, words = _scene()
    click = next(c for c in detect_clicks(audio, RATE, words=words, noise_floor_db=-80.0) if c.in_word)
    path = tmp_path / "repair.wav"
    window_start, _ = write_repair(audio, RATE, click, path)
    repaired, rate = sf.read(path, dtype="float32")
    assert rate == RATE
    offset = int(round(window_start * RATE))
    reference = clean[offset : offset + len(repaired)]
    damaged = audio[offset : offset + len(repaired)]
    error_before = np.abs(damaged - reference).max()
    error_after = np.abs(repaired - reference).max()
    assert error_after < error_before / 10
    # Outside the damaged span the window is the source, untouched.
    first = int(round(click.start * RATE)) - offset
    np.testing.assert_array_equal(repaired[: first - 1], damaged[: first - 1])


def test_interpolate_rebuilds_a_sine() -> None:
    time = np.arange(4000) / RATE
    sine = np.sin(2 * np.pi * 440 * time)
    broken = sine.copy()
    broken[2000:2060] = 0.9
    assert np.abs(interpolate(broken, 2000, 2060) - sine).max() < 1e-3
