# MyBAD — Malaysian Bird Audio Detection

Curation code for **MyBAD**, a bird-presence detection dataset of 3-second clips from Malaysian bird species. It succeeds **SEABAD** (zenodo.org/records/18290494), which will be marked superseded.

| | |
|---|---|
| Data (working dir) | `/Volumes/Evo/MyBAD/` |
| Frozen preliminary snapshot | `/Volumes/Evo/MYBAD_v0/` (reference only; never written to) |
| Full plan | `~/Dropbox/Paper3_DrongoNet_AvianRes/SEABAD_REBUILD_PLAN.md` |
| First use | Retraining DrongoNet for the *Avian Research* revision (AVRES-S-26-00536) |

## What changes from SEABAD

- **Scope:** bird species recorded in Malaysia.
- **Licences:** no CC-\*-ND recordings (SEABAD: 40% of positives).
- **Negatives:** a bird-free 3-s window from the **same recording** as each positive (sources of at least 6 s), topped up with non-bird Xeno-Canto recordings and Malaysian field recordings. SEABAD's negatives came mostly from temperate corpora.
- **Field partition:** independently annotated continuous Malaysian recordings, test-only.
- **Split:** deterministic, grouped by recordist, with published clip IDs.
- **Sample rate:** native-rate clips kept alongside 16 kHz ones.

## Layout

| Path | Contents |
|---|---|
| `positive-label-curation/` | Stages 1–9 (Xeno-Canto metadata → download → dedup → extraction → balancing → QA). Settings in `config.py` (`DATASET_ROOT`, licence filter, `MAX_UPLOAD_DATE = 2026-12-31` freeze) |
| `annotation/` | **MyBAD Pair Picker**, the Qt annotator for paired positive/negative windows (birds) and single negative windows (non-birds). See `annotation/README.md` |
| `build/` | Post-annotation stages 6–10: extract clips, recordist-grouped split, 1:1 balance, blind audit, release |
| `run_build.sh` | Driver for all automatic stages; stops at the human ones and prints what to run |

## Before the next full build

The full stage-by-stage procedure, code changes and open decisions are in **`BUILD_PLAN.md`**. In short:

- **Native rate:** Stage 3 (download) resamples to 16 kHz, and `Stage3a_seed_from_existing_flacs.py` only seeds 16 kHz files. Both need changing to keep native-rate audio.
- **Snapshot date:** run the definitive Stage 1 after 2026-12-31, the metadata freeze.
- **Provenance:** record the commit hash of this repo used for each build step and release.
