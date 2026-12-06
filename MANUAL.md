# MANUAL: things only Kevin can do

Each step says why it is needed. Do them in order. Delete a step once done.

---

## 1. Add the Claude API key

The take planner (which picks the best take of every line) runs on Claude
(`claude-sonnet-5-5`). Gemini is removed from this fork.

1. Open https://platform.claude.com/settings/keys and create a key.
2. In the repo folder, copy the example file:
   ```
   cp .env.example .env
   ```
3. Open `.env` and paste the key after `ANTHROPIC_API_KEY=`.

`.env` is in `.gitignore`. Never commit it. `sleepcut run` reads this `.env`
from any folder you run it in.

Cost: the planner sends only text (the transcript and your script). A
5-minute read is a few cents.

---

## 2. Point every cache at the external drive

The internal disk was down to 119 MB free during the install. Models and
temp files must live on the external drive. Add these lines to `~/.zshrc`,
then open a new terminal:

```
export HF_HOME="/Volumes/External 2TB/ai-models/huggingface"
export TMPDIR="/Volumes/External 2TB/ai-models/sleepcut-cache/tmp"
export PIP_CACHE_DIR="/Volumes/External 2TB/ai-models/sleepcut-cache/pip"
```

---

## 3. Optional: fix Node (only for the browser editor)

Homebrew's node 25.2.1 is broken (missing `libsimdjson.29.dylib`), so
VoiceCut's browser editor did not build. sleepcut reviews in REAPER, so you
do not need it. To fix it anyway:

```
brew reinstall node
```

---

## 4. Record the test read (about 6 minutes)

This is the acceptance test. Record in REAPER, mono or stereo, any sample
rate. Save it as a WAV and save the text you read as a `.txt` file.

1. **First 30 seconds: say nothing.** Sit still. This is the room tone
   that fills every removed sound. Do not touch the mic or the chair.
2. Then read about 5 minutes of a real script. Plant these problems and
   write down roughly when each one happens:
   - 2 coughs (between sentences);
   - 1 line you flub, then read again correctly;
   - 1 sentence you skip completely;
   - some mouth clicks (wet lips, tongue);
   - some heavy breaths;
   - at least 3 long pauses (3 seconds or more) on purpose.
3. Keep the note of what you planted and when. The test report is checked
   against it.

---

## 5. Run it

REAPER must be open. sleepcut opens a new project tab and never touches
your open project.

**Approve mode (default):**

```
cd "/Volumes/External 2TB/github projects/sleepcut"
.venv/bin/sleepcut run ~/path/test.wav --script ~/path/test.txt
```

1. In REAPER, play the "sleepcut edit" track. Coloured regions mark every
   edit: red retake, blue breath, yellow click, orange cough, purple
   misread, grey noise or trim.
2. To reject an edit, delete its region. Do not rename regions.
3. Purple (misread) and grey "noise" regions are flags only. Deleting them
   does nothing.
4. Then:
   ```
   .venv/bin/sleepcut apply ~/path/test_sleepcut
   ```

**Auto mode:** add `--mode auto`. Every edit is applied. Regions still show
what was done.

Outputs go into `test_sleepcut/` beside the recording:

| File | What |
|---|---|
| `sleepcut_final.wav` | the cleaned edit |
| `report.md` | checks |
| `edits.csv` | every edit |
| `rerecord.md` | lines to redo |

The original WAV is never written. The report checks its SHA-256 before and
after.

---

## Why some choices were made

**No CrisperWhisper.** It hears filler words better, but its weights are
licensed for non-commercial use only. The channel is monetised.

**Click repair is our own code, not ffmpeg adeclick.** Both use the same
method (least-squares autoregressive interpolation). Our version repairs
only the clicks we detected, so nothing else in the word changes. ffmpeg's
filter scans the whole stretch and can touch clean audio.
