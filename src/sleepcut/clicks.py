"""Mouth clicks, lip smacks and saliva ticks: find them, then fix them.

A click is a burst of high-frequency energy a few milliseconds long, far
above the high-frequency level around it.  Detection runs on a 3 kHz
high-passed copy of the narration:

    ratio = |hp| / (moving RMS of hp over 20 ms)

and keeps sample runs where the ratio exceeds ``RATIO_THRESHOLD`` and the peak
clears the noise floor, grouped into events no longer than
``CLICK_MAX_SECONDS``.

Second vote (Kevin's listening tool, kaivox ``local_audio.measure``): the
same librosa onset call kaivox makes (22.05 kHz, hop 512).  Its 23 ms hop
fires on every syllable, so it only confirms clicks *between* words, where a
click is the only onset there is.  It is mirrored here rather than imported
because kaivox's package also carries a Gemini client.

Fixes:

* between words: replace a few milliseconds with room tone (overlay edit);
* inside a word: never cut.  Repair in place by least-squares autoregressive
  interpolation (LSAR, Janssen et al. 1986, the family ffmpeg's adeclick
  uses): fit one AR model on the good audio either side, then solve for the
  damaged samples that fit it best.
  The repaired window is written to a small WAV and laid over the source.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

HIGHPASS_HZ = 3000.0
RMS_WINDOW_SECONDS = 0.020
RATIO_THRESHOLD = 6.0
FLOOR_MARGIN_DB = 18.0  # peak must clear the noise floor by this much
CLICK_MAX_SECONDS = 0.006
GROUP_SECONDS = 0.002
DAMAGE_PAD_SECONDS = 0.001
REPAIR_CONTEXT_SECONDS = 0.050
# LSAR needs a model order of about 3x the gap (measured: order 32 on a
# 109-sample gap missed by 0.18; order 330 by 0.0004).
AR_ORDER_PER_GAP_SAMPLE = 3
AR_ORDER_MIN, AR_ORDER_MAX = 32, 600
MIN_FIT_SAMPLES = 4096
PAUSE_PAD_SECONDS = 0.008
KAIVOX_RATE = 22050
KAIVOX_HOP = 512


@dataclass(frozen=True)
class Click:
    start: float  # damaged span, seconds
    end: float
    peak_ratio: float
    in_word: bool
    confirmed: bool  # kaivox onset agreed (only meaningful between words)


def _moving_rms(signal: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(width) / width
    return np.sqrt(np.convolve(signal**2, kernel, mode="same"))


def detect_clicks(
    mono: np.ndarray,
    rate: int,
    *,
    words: Sequence[dict[str, Any]],
    noise_floor_db: float,
    spans: Sequence[tuple[float, float]] | None = None,
) -> list[Click]:
    sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=rate, output="sos")
    hp = sosfiltfilt(sos, mono.astype(np.float64))
    magnitude = np.abs(hp)
    level = _moving_rms(hp, max(int(RMS_WINDOW_SECONDS * rate), 8)) + 1e-9
    floor = 10 ** ((noise_floor_db + FLOOR_MARGIN_DB) / 20)
    spiky = (magnitude / level >= RATIO_THRESHOLD) & (magnitude >= floor)
    hits = np.flatnonzero(spiky)
    if not len(hits):
        return []
    groups: list[list[int]] = [[hits[0], hits[0]]]
    gap = int(GROUP_SECONDS * rate)
    for sample in hits[1:]:
        if sample - groups[-1][1] <= gap:
            groups[-1][1] = sample
        else:
            groups.append([sample, sample])
    cores = [
        (float(w.get("core_start", w.get("start"))), float(w.get("core_end", w.get("end"))))
        for w in words
    ]
    onsets = _kaivox_onsets(mono, rate)
    pad = DAMAGE_PAD_SECONDS
    clicks: list[Click] = []
    for first, last in groups:
        if (last - first) / rate > CLICK_MAX_SECONDS:
            continue
        start, end = first / rate - pad, (last + 1) / rate + pad
        middle = (start + end) / 2
        if spans is not None and not any(a <= middle < b for a, b in spans):
            continue
        clicks.append(
            Click(
                start=max(start, 0.0),
                end=end,
                peak_ratio=float((magnitude[first : last + 1] / level[first : last + 1]).max()),
                in_word=any(a <= middle < b for a, b in cores),
                confirmed=bool(len(onsets) and np.min(np.abs(onsets - middle)) <= 0.035),
            )
        )
    return clicks


def _kaivox_onsets(mono: np.ndarray, rate: int) -> np.ndarray:
    """Onset times exactly as kaivox local_audio.measure computes them."""

    import librosa

    y = librosa.resample(mono.astype(np.float32), orig_sr=rate, target_sr=KAIVOX_RATE)
    envelope = librosa.onset.onset_strength(y=y, sr=KAIVOX_RATE, hop_length=KAIVOX_HOP)
    return np.asarray(
        librosa.onset.onset_detect(
            onset_envelope=envelope, sr=KAIVOX_RATE, hop_length=KAIVOX_HOP, units="time"
        ),
        dtype=float,
    )


# ---------------------------------------------------------------------------
# Repair


def _ar_coefficients(contexts: Sequence[np.ndarray], order: int) -> np.ndarray:
    """Prediction coefficients fitted on every context at once (oldest first)."""

    past, present = [], []
    for context in contexts:
        if len(context) > order:
            rows = np.lib.stride_tricks.sliding_window_view(context, order + 1)
            past.append(rows[:, :order])
            present.append(rows[:, order])
    coefficients, *_ = np.linalg.lstsq(np.vstack(past), np.concatenate(present), rcond=None)
    return coefficients


def interpolate(channel: np.ndarray, start: int, end: int, order: int | None = None) -> np.ndarray:
    """``channel`` with samples [start, end) rebuilt (least-squares AR, LSAR).

    Fit one AR model on the good audio either side, then choose the missing
    samples that make the model's prediction error smallest over every
    prediction that touches them.  Unlike predicting forward and backward and
    blending, this does not drift across a gap of a hundred samples.
    """

    count = end - start
    if order is None:
        order = min(max(count * AR_ORDER_PER_GAP_SAMPLE, AR_ORDER_MIN), AR_ORDER_MAX)
    context = max(MIN_FIT_SAMPLES, order * 8)
    left = channel[max(start - context, 0) : start].astype(np.float64)
    right = channel[end : end + context].astype(np.float64)
    out = channel.copy()
    if len(left) <= order * 2 or len(right) <= order * 2:
        out[start:end] = np.linspace(
            channel[start - 1] if start else 0.0,
            channel[end] if end < len(channel) else 0.0,
            count,
        ).astype(channel.dtype)
        return out
    coefficients = _ar_coefficients([left, right], order)
    error_filter = np.r_[-coefficients, 1.0]  # e[n] = x[n] - sum a_k x[n-order+k]
    segment = channel[start - order : end + order].astype(np.float64)
    rows = len(segment) - order
    matrix = np.zeros((rows, len(segment)))
    for row in range(rows):
        matrix[row, row : row + order + 1] = error_filter
    unknown = np.zeros(len(segment), bool)
    unknown[order : order + count] = True
    known = segment.copy()
    known[unknown] = 0.0
    solution, *_ = np.linalg.lstsq(matrix[:, unknown], -matrix[:, ~unknown] @ known[~unknown], rcond=None)
    out[start:end] = solution.astype(channel.dtype)
    return out


def write_repair(
    audio: np.ndarray, rate: int, click: Click, path: Path
) -> tuple[float, float]:
    """Repaired window around one click as a WAV; returns (window start, end)."""

    if audio.ndim == 1:
        audio = audio[:, None]
    context = int(REPAIR_CONTEXT_SECONDS * rate)
    first, last = int(round(click.start * rate)), int(round(click.end * rate))
    window_start = max(first - context, 0)
    window_end = min(last + context, len(audio))
    window = audio[window_start:window_end].astype(np.float32).copy()
    for channel in range(window.shape[1]):
        window[:, channel] = interpolate(window[:, channel], first - window_start, last - window_start)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, window, rate, subtype="FLOAT")
    return window_start / rate, window_end / rate
