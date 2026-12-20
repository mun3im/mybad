# MyBAD Pair Picker

Qt annotator for MyBAD's paired positive/negative clips (`SEABAD_REBUILD_PLAN.md`, SB-2a and §3a, in `~/Dropbox/Paper3_DrongoNet_AvianRes/`).

For each source recording:
- confirm **one bird-positive 3-s window (P)**;
- if the recording is **≥ 6.5 s** (3 s + 0.5 s clearance + 3 s), also confirm **one bird-free 3-s window (N) from the same file**.

A pair shares device, codec, gain, recordist, site and background, which removes the source cues that let a detector separate the classes without listening for birds.

The same tool is used to check the Xeno-Canto non-bird top-up recordings (SB-2g) under the same rule.

## Rule for negatives

> **If any bird is audible in N, even faint or distant, it is not a negative.**
> When unsure, press **U**: the positive is kept and the negative dropped.

Every file is loaded **at 16 kHz** (MyBAD's locked format), so you hear and see exactly what a 16 kHz recorder captures. Judge only what is audible here: the label means "a bird is audible at 16 kHz".

## Run

```bash
cd ~/Dropbox/Conda/MyBAD/annotation
python3 StageA_pair_annotate_qt.py --list targets.txt --annotator <your-id>   # recommended: the selected target set
python3 StageA_pair_annotate_qt.py --folder /Volumes/Evo/MyBAD/flacs/<Species>
python3 StageA_pair_annotate_qt.py --file /path/to/xc123456_A.flac
```

- `--list` takes one audio path per line (`#` lines are comments). Annotation is budgeted, so queue the species-balanced target set plus reserve (SB-1c), not every download.
- `--log` defaults to `/Volumes/Evo/MyBAD/metadata/pair_annotation_log.csv`. If that folder doesn't exist, it falls back to `./pair_annotation_log.csv`.

## Keys

| Key | Action | Key | Action |
|---|---|---|---|
| Space | play selected window | Tab / ← → | select P / N |
| V | next positive candidate | C | next negative candidate |
| A | place P at view centre | M | place N at view centre |
| X | no valid negative in this file | U | negative uncertain (possible bird) |
| S | save + next | R | reject file (no usable positive) |
| Del | delete selected window | Z / F / + / − | zoom to selection / full / in / out |
| N / P | next / previous file | 1, 2 | select window by number |

Boxes can be dragged in time. P is yellow (green when selected) and N is cyan (blue when selected). In the queue, 1️⃣ means P only and 2️⃣ means P + N.

## How candidates are proposed (`pair_core.py`)

- **P**: detected events (Sprengel blob detector from the base tool), loudest in-window spectral power first.
- **N**: candidates are ranked, non-overlapping 3-s windows, at least **0.5 s** from P and never below **−70 dBFS** (digital silence).
  - **Tier 1** windows keep 0.5 s from every detected event. **Tier 2** windows contain detected sound and come after tier 1. The detector can't tell a cicada from a bird, so in tier 2 accept only if the sound is not a bird.
  - Within a tier, candidates are ordered **loudest first, deliberately**. Quietest-first would build a negative class of gaps between calls and teach "loud = bird".

**Saving is refused** if N is within 0.5 s of P, or if N is below −70 dBFS.

## Outputs

- **Sidecar `<audio>.txt`** (Audacity label format): `start<TAB>end<TAB>pos|neg`. A zero-length file means rejected.
- **Annotation log (CSV, append-only, latest row per file wins)**: one row per save or reject, with columns `pair_core.LOG_FIELDS`:
  - annotator, timestamp, tool version;
  - P and N times, RMS and peak dBFS;
  - N status (`accepted` / `none_valid` / `uncertain` / `not_offered_short`), N tier, N clearance from events, P–N gap;
  - number of N candidates, estimated bandwidth (for the codec check).

## Tests

```bash
python3 -m unittest test_pair_core -v                      # GUI-free logic
QT_QPA_PLATFORM=offscreen python3 test_pair_gui_smoke.py   # drives the real window on synthetic audio
```

## Base tool

`vendor/` holds unmodified copies of the MyGardenBird Stage 4 Qt annotator ("BirdClip Picker"); see `vendor/VENDORED.md` for the source commit. This tool subclasses it and doesn't edit it.

One PySide 6.12 pitfall is worked around in the subclass: a `@Slot` that *overrides* a base-class slot runs in the emitting worker thread, even over a queued connection. The load and detect handlers therefore have new names (`_on_pair_loaded`, `_on_pair_detected`) instead of overriding `_on_loaded`/`_on_detected`.
