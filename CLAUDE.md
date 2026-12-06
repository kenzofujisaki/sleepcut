# sleepcut

Sleep-narration cleanup for Kevin's sleep channel. Fork of VoiceCut
(github.com/vectozavr/voicecut, MIT; keep LICENSE and credits). Remote
`upstream` = vectozavr/voicecut. Single user.

Input: a raw narration WAV from REAPER plus the script he read. Output: a
cleaned edit on the REAPER timeline (new project tab), a WAV, an edit list,
a report, and a re-record list.

## Commands

- `.venv/bin/sleepcut run REC.wav --script REC.txt [--mode auto]`
- `.venv/bin/sleepcut apply REC_sleepcut/` (approve mode, after review)
- Tests: `.venv/bin/python -m pytest -q tests -p no:cacheprovider`
  - `tests/sleepcut/` is ours. Upstream suite: 4 tests fail on clean
    upstream too (3 Ollama, 1 keychain that breaks on the space in
    "External 2TB"). Don't chase them.
- Install needs every cache on the external drive (internal disk nearly
  full). See MANUAL.md section 2.

## Standing rules (Kevin's directive, 2026-11-30, load-bearing)

1. **No Gemini, ever.** The planner is Claude (`claude-sonnet-5-5`), text
   only. kaivox's model half calls Gemini, so only its local measurement is
   used, and it is mirrored, not imported.
2. **Never write the original WAV.** Everything goes into `<stem>_sleepcut/`.
   REAPER items read the original read-only. The report checks its SHA-256.
3. **Pauses keep their original length.** `--pause-policy original` is the
   default for audio. Removed sounds become room tone of the same length,
   never digital silence.
4. Room tone comes from the first 30 s of the recording (Kevin records
   silence first), with VoiceCut's ambience search as fallback.
5. Clicks inside words are repaired (LSAR), never cut.
6. Order: raw, cleanup, levelling. Gain only: no compressor, limiter or EQ.
   Target -23 LUFS, ceiling -3 dBTP, per line at most ±6 dB.
7. No AI voice patching (no ElevenLabs). A line with no clean take goes to
   `rerecord.md`; the planner can only select words that were spoken.
8. Anything only Kevin can do goes in MANUAL.md.

## How it fits together

- `src/voicecut/` upstream pipeline, patched: Claude planner, `--script`,
  `original` pause policy, session room tone, `breath_probabilities.npy`.
- `src/sleepcut/timeline.py` the core. Edits from VoiceCut's
  `05_final/final_boundary_plan.json` (one per join, plus trims and
  detector overlays), assembled into items. Rejecting every edit renders the
  source bit for bit; that test guards the whole model.
- `sounds.py` coughs/bumps, `clicks.py` clicks + repair, `level.py`,
  `reaper.py` (transport copied from kaimusic-808's reaper_bridge.py),
  `report.py`, `script.py`, `cli.py`.

## Gotchas

- **VoiceCut keeps a cough.** Its pause finder calls any speech-level sound
  over 40 ms "speech" and ignores word alignment on purpose. `sounds.py`
  exists for this. Tonal sounds outside words are only flagged: they may be
  words Whisper missed.
- `breath_cleanup="off"` disables ALL pause cleaning, not just breaths.
- A cut's gap lands up to ~30 ms off the narrator's pause (refined word
  edges). Untouched pauses hold within 10 ms. Report this honestly.
- LSAR click repair needs a model order of about 3x the gap length. Order 32
  on a 109-sample gap failed (error 0.18); order 330 gave 0.0004.
- Fades are linear (REAPER shape 0) with ramp (n+0.5)/len, so a crossfade
  sums to exactly 1 and REAPER plays what the WAV renderer wrote.
- `voicecut` reads `.env` from the current folder; `sleepcut` passes the
  repo's `.env` explicitly.
