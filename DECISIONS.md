# Decisions

One line each: date, what was chosen, why, what was rejected. Append only.

- 2026-11-30: New repo (fork of VoiceCut), not a kaimusic module. Kevin's choice (option B). Rejected: building inside kaimusic.
- 2026-12-02: CrisperWhisper excluded. Its weights are non-commercial and the channel is monetised. Rejected: verbatim ASR for fillers.
- 2026-12-02: Claude (`claude-sonnet-5-5`) replaces Gemini as planner, text only, structured JSON output. Kevin's no-Gemini rule. Cost: VoiceCut's own benchmark puts text-only planners near 0.92 F1 vs 0.98 with audio; the script input is the compensation. Rejected: any Google model.
- 2026-12-02: New `original` pause policy as the audio default. Neither `semantic` (shortens long pauses) nor `cuts` (no room tone) keeps sleep pacing. Rejected: retuning `semantic` class limits.
- 2026-12-02: Session room tone = quiet runs in the first N seconds (default 30), fallback to VoiceCut's ambience, then the quietest run (original policy only). Rejected: changing upstream "unavailable" behaviour for other policies.
- 2026-12-02: Edit model built on VoiceCut's boundary plan; rejecting a join merges its neighbours back. Gives exact undo with no re-render of VoiceCut. Rejected: re-running cut_render per approval.
- 2026-12-02: Own cough/noise detector (loud, outside word cores, spectral flatness >= 0.20). VoiceCut kept a planted cough. Tonal events only flagged. Rejected: PANNs classifier for now (disk space; can come later, checkpoint on the external drive).
- 2026-12-02: Click repair by our own LSAR, order 3x gap. Repairs only detected clicks. Rejected: ffmpeg adeclick (touches the whole window), forward/backward AR blend (drifted, 0.18 error).
- 2026-12-02: kaivox onset detection mirrored, not imported, and used only as a second vote between words. Its package carries a Gemini client; its 23 ms hop fires on every syllable inside words.
- 2026-12-02: Levelling is per-line gain (±6 dB, 1 dB deadband) plus one global gain to -23 LUFS, stopping at -3 dBTP. No limiter. Gain splits sit in the quiet 50 ms outside words with 20 ms crossfades. Rejected: compression, any limiter.
- 2026-12-02: Approve mode = delete a region to reject an edit, then `sleepcut apply`. Simplest action in REAPER, no custom UI. Rejected: renaming regions, a browser review page.
- 2026-12-02: REAPER items use linear fades (shape 0) so the REAPER result matches sleepcut's WAV. Rejected: equal-power fades (would differ from the render).
