"""Loud non-speech sounds between words: coughs, throat clears, bumps.

VoiceCut finds pause content from the waveform alone and calls anything at
speech level "speech", so a cough inside a pause survives the cut and splits
the pause in two.  This detector looks for speech-level stretches that no
transcribed word covers and sorts them by sound:

* broadband and noisy (high spectral flatness): ``cough`` (cough, throat
  clear, sniff, bump, chair).  Replaced with room tone of the same length.
* tonal (low flatness): it may be a word the transcript missed, so it is only
  flagged (``noise`` with action ``flag``) and never removed automatically.

Every event is a source-time span; ``sleepcut.timeline`` turns it into an
overlay edit, so the pause keeps its length.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Sequence

import numpy as np

FRAME_SECONDS = 0.020
HOP_SECONDS = 0.010
LOUD_BELOW_SPEECH_DB = 20.0  # louder than speech_db - 20 counts as loud
WORD_MARGIN_SECONDS = 0.060  # word edges are soft; keep clear of them
MIN_EVENT_SECONDS = 0.050  # shorter than this is a click (see clicks.py)
MERGE_GAP_SECONDS = 0.080
PAD_SECONDS = 0.040  # the event's soft start and decay
FLATNESS_NOISY = 0.20


@dataclass(frozen=True)
class Sound:
    start: float
    end: float
    kind: str  # cough | noise
    action: str  # room_tone | flag
    flatness: float
    peak_db: float


def _frames(mono: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """dB and spectral flatness per frame."""

    size, hop = int(FRAME_SECONDS * rate), int(HOP_SECONDS * rate)
    count = max((len(mono) - size) // hop + 1, 0)
    if count == 0:
        return np.zeros(0), np.zeros(0)
    index = np.arange(size)[None, :] + hop * np.arange(count)[:, None]
    frames = mono[index].astype(np.float64)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-10))
    power = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2 + 1e-20
    flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
    return db, flatness


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2], strict=False))


def detect_sounds(
    mono: np.ndarray,
    rate: int,
    *,
    words: Sequence[dict[str, Any]],
    speech_db: float,
    spans: Sequence[tuple[float, float]] | None = None,
) -> list[Sound]:
    """Loud stretches outside every word, inside ``spans`` (kept audio)."""

    db, flatness = _frames(mono, rate)
    if not len(db):
        return []
    times = np.arange(len(db)) * HOP_SECONDS + FRAME_SECONDS / 2
    candidate = db >= speech_db - LOUD_BELOW_SPEECH_DB
    for word in words:
        start = float(word.get("core_start", word.get("start", 0.0)))
        end = float(word.get("core_end", word.get("end", 0.0)))
        candidate &= ~((times >= start - WORD_MARGIN_SECONDS) & (times < end + WORD_MARGIN_SECONDS))
    if spans is not None:
        inside = np.zeros(len(db), bool)
        for start, end in spans:
            inside |= (times >= start) & (times < end)
        candidate &= inside
    runs = _runs(candidate)
    merged: list[list[int]] = []
    gap = int(MERGE_GAP_SECONDS / HOP_SECONDS)
    for start, stop in runs:
        if merged and start - merged[-1][1] <= gap:
            merged[-1][1] = stop
        else:
            merged.append([start, stop])
    sounds: list[Sound] = []
    for start, stop in merged:
        if (stop - start) * HOP_SECONDS < MIN_EVENT_SECONDS:
            continue
        loud = candidate[start:stop]
        flat = float(np.median(flatness[start:stop][loud]))
        noisy = flat >= FLATNESS_NOISY
        sounds.append(
            Sound(
                start=max(times[start] - FRAME_SECONDS / 2 - PAD_SECONDS, 0.0),
                end=times[stop - 1] + FRAME_SECONDS / 2 + PAD_SECONDS,
                kind="cough" if noisy else "noise",
                action="room_tone" if noisy else "flag",
                flatness=flat,
                peak_db=float(db[start:stop].max()),
            )
        )
    return sounds
