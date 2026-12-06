"""Shared fixture: a real VoiceCut render of a small planted episode."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voicecut import cut_render
from voicecut.common import write_json
from voicecut.mfa_alignment import MFAAlignmentError

RATE = 16_000
FLOOR = 1e-4


def _tone(duration: float, amplitude: float = 0.1) -> np.ndarray:
    time = np.arange(int(duration * RATE)) / RATE
    signal = amplitude * np.sin(2 * np.pi * 300 * time)
    ramp = int(0.01 * RATE)
    signal[:ramp] *= np.linspace(0.0, 1.0, ramp)
    signal[-ramp:] *= np.linspace(1.0, 0.0, ramp)
    return signal.astype(np.float32)


LAYOUT = [
    # 3 s of session room tone first.
    ("Soft", 3.00, 3.30),
    ("rain.", 3.35, 3.70),
    # a 2.3 s deliberate pause
    ("The", 6.00, 6.25),
    ("river,", 6.30, 6.70),
    # a cough at 7.2 s inside this pause
    ("flows.", 7.90, 8.30),
    ("bad", 9.00, 9.30),  # the flubbed take, dropped
    ("Slowly", 10.20, 10.60),
    ("now.", 10.65, 11.00),
]


@pytest.fixture()
def rendered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(5)
    audio = (FLOOR * rng.standard_normal(12 * RATE)).astype(np.float32)
    for _text, start, end in LAYOUT:
        first = int(start * RATE)
        audio[first : first + int((end - start) * RATE)] += _tone(end - start)
    cough = int(7.2 * RATE)
    audio[cough : cough + int(0.25 * RATE)] += (
        0.05 * rng.standard_normal(int(0.25 * RATE))
    ).astype(np.float32)
    source = tmp_path / "episode.wav"
    sf.write(source, audio, RATE, subtype="FLOAT")
    words = [
        {"id": i, "text": t, "start": s, "end": e} for i, (t, s, e) in enumerate(LAYOUT)
    ]
    plan = tmp_path / "take_plan.json"
    write_json(
        plan,
        {
            "status": "complete",
            "line_gap_seconds": 0.25,
            "words": words,
            "items": [
                {"first_id": 0, "last_id": 4, "text": "Soft rain. The river, flows.", "break_after": "sentence"},
                {"first_id": 6, "last_id": 7, "text": "Slowly now.", "break_after": "sentence"},
            ],
        },
    )

    def no_mfa(**_: object):
        raise MFAAlignmentError("mfa_runtime_failed", "not installed in tests")

    monkeypatch.setattr(cut_render, "mfa_core_timings", no_mfa)
    # sleepcut always runs with breath cleanup on; the model itself is not
    # under test, so it hears no breaths.
    monkeypatch.setattr(
        cut_render,
        "breath_probabilities",
        lambda mono, rate, **_: np.zeros(len(mono) // 160 + 1, np.float32),
    )
    manifest = cut_render.render_take_plan(
        audio_path=source,
        plan_path=plan,
        output_dir=tmp_path / "final",
        pause_policy="original",
        room_tone_seconds=2.5,
        breath_cleanup="replace",
    )
    boundary = json.loads(Path(manifest["final_boundary_plan"]).read_text())
    return audio, boundary, manifest


