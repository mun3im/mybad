# MyBAD-Field: event annotation protocol

For the **independent annotator**: someone who has **not** seen any detector output for these recordings. Rules: `EVALUATION_RULES.md`.

## Tool
**Audacity** (free), with a label track.
- **Open the file:** `field/sessions/<session_id>.flac`. It's 16 kHz, so everything you can see and hear is in scope.
- **Spectrogram view:** 0–8 kHz, window 1024.
- **Mark each event:** select its time span in the label track and type its label.
- **Export:** *File → Export → Export Labels…* → `field/labels/<session_id>__<annotator>.txt` (tab-separated `start end label`).

## What to label

| Label | Use for |
|---|---|
| `bird` | Any bird vocalisation **audible at 16 kHz**: song, call, distant or faint. Includes poultry, city birds and caged birds |
| `bird?` | Possibly a bird, but you can't be sure, e.g. a faint chirp that could be an insect or frog |

Nothing else needs a label. Insects, frogs, rain, wind, traffic and speech are simply left unlabelled.

## How to draw events
- Tight around the vocalisation, from first to last audible energy.
- Calls separated by **less than 0.5 s** form **one** event; label them together.
- Overlapping birds form one event spanning the union.
- If unsure where a faint call ends, err slightly wide.
- When in doubt between `bird` and `bird?`, use `bird?`. It's excluded from scoring, which is better than a wrong label either way.

## Pace and checks
- Expect about 1 working day per 2–3 h of audio. Take breaks every 45 min; fatigue misses faint birds.
- Scan the spectrogram first, then listen to every stretch with visible energy. Also listen to at least 1 minute in every 10 at random: faint birds can be invisible on the spectrogram.
- At the end of each session, note in the log the minutes annotated and anything unusual.

## Independence and freezing
- Don't run or look at any detector on these files until your labels are frozen.
- When a session is finished, run `python3 field_tools.py freeze-labels`, which records the SHA-256 of every label file. After freezing, a label file may only change in a new, versioned revision.

## Double annotation
A second annotator independently labels the sessions marked `double=1` in `sessions.csv` (at least 10% of test hours). Don't compare notes until both have frozen their labels.
