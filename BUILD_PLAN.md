# MyBAD — semi-automatic build plan

**Drafted:** 2026-12-20
**Target:** MyBAD complete in February 2027 (feeds the *Avian Research* revision, due 30 April 2027 if the extension is granted)
**Context:** `~/Dropbox/Paper3_DrongoNet_AvianRes/SEABAD_REBUILD_PLAN.md` (why and what); this file is **how**: stage by stage, code changes, and the decisions still needed.

Every stage is **automatic (A)** except annotation and audit, which are **human (H)**. Automatic stages are idempotent and resumable: re-running one skips finished work. Each writes its outputs, a log, and the git commit hash of this repo it ran from (reviewer request R3-9).

---

## Non-bird download — running since 2026-12-20

- **Bats left out** (decided 2026-12-20): mostly ultrasonic, and 256 kHz WAVs that download very slowly. `config.NONBIRD_GROUPS` = grasshoppers, frogs, land mammals.
- **Stage 1b results (pre-freeze snapshot):** 3,774 recordings after the ND and < 3 s filters (Orthoptera 3,464 · land mammals 179 · frogs 131). ND removed 50% of land mammals and 42% of frogs.
- **Download size:** 95% WAV, many at 96–256 kHz; about 109 h of audio, roughly 75–150 GB. Measured about **50 KB/s**, so expect **about 50 GB by 31 December**.
- **Fetch order:** frogs and land mammals first, Malaysian first, then smallest expected file, so large ultrasonic WAVs arrive last.
- **Running detached:** `nohup ./run_build.sh nonbird-download --workers 3 >> /Volumes/Evo/MyBAD/metadata/Stage3b_nonbirds_run.log 2>&1 &`
- **Rerun safety:** Stage 3b can be stopped and re-run any time until the freeze:
  - re-running fetches only what's missing;
  - files deleted by hand are fetched again;
  - unrecorded files on disk are adopted without downloading;
  - partial downloads restart;
  - a lock file prevents two runs at once.

  After the freeze, rerun `nonbird-meta` and then `nonbird-download` to pick up late uploads.
- **Birds at native rate:** `./run_build.sh birds-native` replaces the 16 kHz v0 clones with original files, deleting the clone only after the original validates. Annotations carry over: the sidecar is shared by filename stem, the annotator's `--list` falls back to the new extension, and Stage 6 matches the log by stem. Avoid running it on files that are open in the annotator at that moment.

## Scripts (built 2026-12-20)

| Stage | Script | Status |
|---|---|---|
| driver | `run_build.sh` (`queue-birds`, `nonbird-meta`, `nonbird-download`, `queue-nonbirds`, `post`, `audit-report`, `release <v>`, `test`) | ✅ |
| shared | `positive-label-curation/mybad_common.py` (naming identical to Stage 3, audio I/O, provenance, Wilson CI, round-robin) | ✅ |
| 1a | `Stage1_xc_fetch_bird_metadata.py` (existing). It already drops ND and < 3 s before writing the pool, so C2 needed no change | ✅ |
| 1b | `Stage1b_xc_fetch_nonbird_metadata.py` (C3) | ✅ |
| 3b | `Stage3b_download_originals.py` (C4): verbatim originals, SHA-256, decoded length; < 3 s deleted and not recorded; **idempotent** (lock, resume, adopt, dedupe); `--replace-nonnative`; priority order. Offline tests in `test_stage3b.py` | ✅ |
| 4 | `Stage4_deduplicate_flac.py` (existing): not yet adapted (C5). Stage 6 accepts `--exclude-ids` for its output | ⬜ |
| 4b | `Stage4b_build_annotation_queues.py` (C6): `--kind birds` / `--kind nonbirds` | ✅ |
| 5 | `annotation/StageA_pair_annotate_qt.py` (C7): bird mode, plus **non-bird mode** (auto from folder; one N at the loudest sound; `--mode`) | ✅ |
| 6 | `build/stage6_extract_clips.py` (C8): from sidecars → 16 kHz and native clips | ✅ |
| 7 | `build/stage7_split.py` (C11a): recordist-grouped hash split, no seed | ✅ |
| 8 | `build/stage8_balance.py` (C9): **1:1 per partition**, pairs kept whole, species-balanced, `--exclude-clips` | ✅ |
| 9 | `build/stage9_audit.py` (C10): `sample` / `listen` (blind, terminal) / `report` (Wilson CIs, exclusions) | ✅ |
| 10 | `build/stage10_manifest.py` (C11b): release folder, manifest, SHA256SUMS, DATASHEET, PROVENANCE | ✅ |

**Stage order changed from the original table below:** split (7) now comes **before** balance (8), because B3 requires 1:1 *per partition*. The audit (9) runs on the balanced set, and its failures are fed back into Stage 8 (`run_build.sh audit-report`) before release (10). The legacy Stages 5–9 in `positive-label-curation/` (RMS extraction, SEABAD-style balancing, onset QA) are superseded by the annotator plus `build/`.

**Tests:**
- `annotation/`: 20 unit tests, plus a GUI smoke test covering bird and non-bird modes.
- `build/test_build_stages.py`: an end-to-end synthetic run of Stages 6–10.

Run all with `./run_build.sh test`.

## Phase 0 — started 2026-12-20 ("get something running, grow later")

**Decisions (2026-12-20):**

| ID | Decision |
|---|---|
| B1 | **Reuse the v0 16 kHz bird files now.** Rerun Stage 1 after the freeze and fetch native-rate originals later, as a growth step |
| B2 | **15k bird recordings first,** then grow from the reserve and later rounds |
| B3 | **1:1 positives to negatives** |
| B4–B7 | After B1–B3 are running, look for suitable algorithms |

**Done:**
- v0 bird FLACs **APFS-cloned** into `/Volumes/Evo/MyBAD/audio/birds/`: 27,752 files, 568 species folders, 59 MB used. v0 is untouched, and annotation sidecars are written only in MyBAD.
- v0 Stage 1/3 metadata copied to `metadata/v0_import/`.
- Annotator pair minimum set to **6.5 s** (tests updated, all passing).
- **Stage 4b** (`positive-label-curation/Stage4b_build_annotation_queues.py`) built the queue:
  - Pool: 27,750 eligible recordings, 566 species; 25,747 can pair.
  - **`metadata/queues/birds_15k.txt`**: covers all 566 species in 35 rounds; 14,625 can pair; about 62 h at 15 s/file.
  - `birds_reserve.txt`: 3,000 more.
  - Full ranking in `birds_queue.csv`; report in `birds_queue_report.txt`.
- Smoke test on the first real queue files: loads in about 0.1 s each; P plus 7–10 N candidates; the top N is mostly tier 2, so listen carefully.

**Start annotating:**
```
python3 ~/Dropbox/Conda/MyBAD/annotation/StageA_pair_annotate_qt.py \
    --list /Volumes/Evo/MyBAD/metadata/queues/birds_15k.txt --annotator <id>
```
The log goes to `/Volumes/Evo/MyBAD/metadata/pair_annotation_log.csv`.

**After the first ~300 files:** measure negative yield (`neg_status` counts in the log) and revisit B2/B3 sizing.

**Deferred to the growth phase:** Stage 4 dedup (duplicates dropped at extraction); non-bird download (Stages 1b/3) and the annotator's non-bird mode; native-rate originals (Stage 1 rerun after the freeze); B4–B7.

**Limitation while on v0:** 16 kHz audio means content above 8 kHz is inaudible during annotation; the annotator warns on every file. Negatives accepted now should be re-checked at native rate when originals are fetched, or the limitation reported.

---

## 0. Two conflicts noted at planning time (resolved by Phase 0 decisions)

1. **"Birds, done" refers to MYBAD_v0,** which can't be used as-is under the decisions already made.
   - v0's Stage 1 ran on 6 Dec 2026, before the `MAX_UPLOAD_DATE = 2026-12-31` freeze.
   - Its downloads are **16 kHz conversions**, but native rate was decided (S5).
   - The annotator also needs native-rate audio for full-band listening.
   - **Recommendation (B1):** re-run Stage 1 after 31 Dec, and re-download **original files verbatim** (no conversion). v0 took about four days unattended for 28k files, and space is ample (984 GB free on Evo; originals estimated at 100–150 GB).
   - v0 stays frozen as the fallback.
2. **"Birds > 6 s" needs to be ≥ 6.5 s.** A positive (3 s) plus the 0.5 s clearance plus a negative (3 s) needs 6.5 s, so 6.0–6.5 s recordings can never yield a valid pair. The annotator currently offers negatives from 6.0 s and then refuses to save them. Change `PAIR_MIN_DURATION` to 6.5 s (code change C7). In v0, 25,683 of 28,080 recordings (91%) are ≥ 6.5 s.

---

## 1. Directory layout (`/Volumes/Evo/MyBAD/`)

```
metadata/                      stage CSVs, run logs, reports, annotation log, queues/
audio/<group>/<Species_name>/  ORIGINAL files as downloaded (mp3/wav/…), plus .txt annotation sidecars
    groups: birds, grasshoppers, frogs, land_mammals, bats
clips/native/{pos,neg}/        extracted 3-s clips at native sample rate (mono)
clips/16k/{pos,neg}/           the same clips, 16 kHz mono PCM_16 (model input)
field/                         own recordings (separate track; joins at Stage 9)
release/                       final dataset package (Stage 10)
```

---

## 2. Stages

| Stage | A/H | What it does | Output |
|---|---|---|---|
| **1a** Bird metadata | A | Malaysian bird species scope; tiered recording pool (Malaysia → region → anywhere), capped per species (existing logic). **ND licences dropped. Recordings < 3 s dropped at the first point they are seen, so they never enter any CSV, the pool included.** Run after 2026-12-31 | `Stage1out_xc_bird_metadata.csv` |
| **1b** Non-bird metadata (new) | A | `grp:` ∈ {grasshoppers, frogs, land mammals, bats} × `cnt:` ∈ the 11 ASEAN countries; same ND and < 3 s rules; `group` column. Sizing on 2026-12-20 (before filtering): grasshoppers 3,539 · land mammals 359 · frogs 246 · bats 23. **The ND share may be high** (frogs, Malaysia: 40 of the first 50) | `Stage1out_xc_nonbird_metadata.csv` |
| **2** Analyse | A | Counts per group, species, country, licence, length and format; stop-check before the long download | `Stage2_report.txt` |
| **3** Download originals | A | Download each XC original **verbatim** into `audio/<group>/<Species>/xc<id>_<q>.<ext>`, with no resampling. Record SHA-256, bytes, format, sample rate, channels and **decoded duration**. Any file whose decoded length is under 3.0 s (XC lengths are whole seconds) is deleted and **its row removed**, so no < 3 s recording survives into any output. Resumable; skips existing files | `Stage3out_downloads.csv` |
| **4** Deduplicate | A | FAISS near-duplicate detection (existing Stage 4), within each group, on decoded 16 kHz mono audio in memory | `Stage4out_unique.csv` |
| **4b** Annotation queues (new) | A | Per-group `--list` files in **round-robin species order** (each pass takes one recording per species; quality A first, Malaysian tier first). If annotation has to stop early, what's done is still species-balanced | `metadata/queues/{birds,nonbirds}.txt` |
| **5** Annotation | **H** | MyBAD Pair Picker (§3). **Birds:** confirm P = loudest 3 s; if ≥ 6.5 s, confirm N from the negative-seek algorithm. **Non-birds:** confirm N = loudest 3 s with no bird audible | `.txt` sidecars + `pair_annotation_log.csv` |
| **6** Extract clips | A | From the sidecars: native-rate mono clip and 16 kHz mono PCM_16 clip per window, named `xc<id>_<q>_<onset_ms>_<pos|neg>.wav`. Clip metadata joined from the annotation log (tier, levels, bandwidth, annotator). Replaces the old Stage 5's automatic RMS window choice | `Stage6out_clips.csv` |
| **7** Balance | A | Positives: diversity-aware per-species cap (existing Stage 6 algorithm). Negatives: report and balance composition (same-recording / XC non-bird / field). Class ratio per B3. **Pairs are kept or dropped together** (B5) | `Stage7out_balanced.csv` |
| **8** QA audit | **H** + A | Spectrogram sheets (existing Stage 7) and a **second-listener audit** of a Cochran-sized random sample (n ≥ 639 negatives, plus a positive sample). Fixes are made in the annotator, then Stages 6–7 re-run for the affected files | `Stage8_audit.csv`, contamination rate with CI |
| **9** Split | A | Deterministic hash split 80/10/10, **grouped by recordist** (pairs and a recordist's clips stay together). Field continuous recordings are test-only; a separate calibration session is kept for thresholds. Reports balance and species coverage per partition | `Stage9out_split.csv` |
| **10** Manifest and release | A | `mybad_clips.csv` (one row per clip: partition, label, source, group, xc_id, recordist, country, species, family, order, licence, orig format and rate, onset, levels, tier, qa status), SHA-256 list, datasheet, changelog vs SEABAD, code commit | `release/` |

**Driver:** `run_build.sh <stage|all>` runs the automatic stages in order and stops before 5 and 8 (human), printing what to do next. Each stage refuses to run if its input CSV is missing or older than an upstream output.

---

## 3. Annotation (Stage 5): what the human does

**Birds** (`audio/birds/…`, queue `birds.txt`):
1. **P** is proposed at the **loudest** detected 3-s event. Listen (Space). Move it or pick another (V) if it isn't the clearest call of the labelled species. R rejects the file if no usable bird call exists.
2. **N** is proposed only for recordings ≥ 6.5 s, by the **negative-seek algorithm** below. Listen to all 3 s at native rate. If **any** bird is audible, press C for the next candidate. Press X if none is clean, or U if unsure (the negative is dropped and P kept).
3. Press S to save and move to the next file.

**Non-birds** (`audio/grasshoppers|frogs|land_mammals|bats/…`, queue `nonbirds.txt`). This needs a **new non-bird mode** (C7), detected automatically from the path:
1. **One window, labelled N,** proposed at the **loudest** detected 3-s event, so the negatives contain the animal sound itself (the hard, bird-like cases). Same rule: if a bird is audible in it, choose another window (V) or reject (R).
2. No pair; one window per recording. Bats are ultrasonic, so expect few usable clips at 16 kHz.

**Negative-seek algorithm** (already in `annotation/pair_core.py`, tested):
- **Candidates:** every 3-s window on a 0.25 s grid.
- **Exclusions:** windows within **0.5 s** of P, and windows quieter than **−70 dBFS** (digital silence).
- **Tier 1:** windows at least 0.5 s clear of every detected sound event (Sprengel blob detector).
- **Tier 2:** windows that contain detected events. These may hold insects or frogs, the valuable hard negatives, and need careful listening.
- **Ranking:** tier first, then **loudest first**. Quietest-first would make "quiet" a proxy for "no bird", the loudness confound.
- **Offer:** up to 10 non-overlapping candidates, cycled with C. Save is refused if the P–N gap is < 0.5 s or N is below the floor.
- *Optional (B6):* show a BirdNET maximum-score flag beside each candidate as **advice only**, never as an automatic filter. Filtering on a model would throw out bird-like hard negatives, and DrongoNet itself must never be used, since it is the model being evaluated.

**Budget:** about 15 s per bird file and 10 s per non-bird file.

| Annotated set | Time |
|---|---|
| All ~28k bird recordings | ~115 h |
| 15k bird recordings | ~60 h |
| Non-birds (≤ 3k) | ~8 h |

The round-robin queue means stopping at any point leaves a balanced set (B2). The **expected negative yield** from bird pairs is unknown until annotation starts (dense focal recordings). Measure it on the first 300 files and revisit B3.

---

## 4. Code changes

| ID | Change | Where | Effort |
|---|---|---|---|
| C1 | Config: groups, ASEAN list for non-birds, `AUDIO_DIR`/`CLIPS_DIR`/`RELEASE_DIR`, min length 3.0 s at the earliest filter | `positive-label-curation/config.py` | 0.2 d |
| C2 | Stage 1a: apply the < 3 s filter before the pool CSV is written; check that the ND token covers all variants | `Stage1_xc_fetch_bird_metadata.py` | 0.3 d |
| C3 | Stage 1b (new): non-bird fetch per group × ASEAN country, with the same filters; `group` column | new `Stage1b_xc_fetch_nonbird_metadata.py` | 0.5 d |
| C4 | Stage 3: download originals verbatim into group/species dirs; SHA-256, decoded duration, format and rate; drop < 3.0 s and their rows. Retire Stage 3a (v0 holds only 16 kHz conversions, nothing to seed) | `Stage3_download_and_convert.py` | 1 d |
| C5 | Stage 4: decode originals; run per group | `Stage4_deduplicate_flac.py` | 0.5 d |
| C6 | Stage 4b (new): round-robin queue builder and progress report | new `Stage4b_build_annotation_queues.py` | 0.5 d |
| C7 | Annotator: `PAIR_MIN_DURATION = 6.5`; **non-bird mode** (one N window at the loudest event; group from path); log `group`; optional BirdNET flag (B6). Add tests | `annotation/` | 1–1.5 d |
| C8 | Stage 6 (rewrite of old Stage 5): extract from sidecars at native rate and 16 kHz | `Stage5_extract_wav_from_flac.py` → `Stage6_extract_clips.py` | 1 d |
| C9 | Stage 7: balancing adapted to pos/neg, composition reporting, pair integrity | from `Stage6_balance_species.py` | 1 d |
| C10 | Stage 8: audit sampler and contamination CI; reuse Stage 7 spectrogram sheets | from `Stage7_qa_spectrograms.py` | 0.5 d |
| C11 | Stage 9 split (recordist-grouped hash) and Stage 10 manifest, checksums and datasheet | new | 1 d |
| C12 | `run_build.sh` driver; commit hash in every run log | new | 0.3 d |

The old Stages 8–9 (onset adjuster, apply corrections) are folded into the annotator plus a re-run of Stage 6. Total: about **8–9 days of code**, mostly before the 31 Dec freeze run.

---

## 5. Decisions needed

| ID | Decision | Recommendation |
|---|---|---|
| **B1** | Birds: re-download originals after the freeze, or reuse the v0 16 kHz files | ✅ **Decided 2026-12-20: reuse v0 16 kHz now** (APFS clone); re-download originals later as a growth step |
| **B2** | How many bird recordings to annotate | ✅ **Decided 2026-12-20: 15k first** (`birds_15k.txt`), grow later |
| **B3** | Class balance once negatives are known | ✅ **Decided 2026-12-20: 1:1**, downsampling positives per partition (species-balanced) |
| B4 | Include bats? | Yes, but expect near-zero usable clips (ultrasonic) |
| B5 | Keep pos/neg pairs together in balancing | Yes: needed for the paired metric (R2-1) and for pair integrity in the split |
| B6 | BirdNET advisory flag in the annotator | Optional. Advice only, never a filter |
| B7 | Field-recorded negatives: training as well, or test only? | Separate sessions go to training; the continuous annotated sessions stay test-only |

---

## 6. Schedule

| When | Work |
|---|---|
| 20–31 Dec 2026 | C1–C7 and C12 code changes with tests · decide B1–B3 · dry-run Stages 1–4 on a small species subset |
| 1–5 Jan 2027 | **Stage 1a/1b** (definitive, post-freeze) → Stage 2 check → **Stage 3** downloads (several days, unattended) |
| ~6–10 Jan | Stage 4 dedup → Stage 4b queues → **start Stage 5 annotation**; measure the negative yield on the first 300 files, revisit B3 |
| Jan–mid Feb | Stage 5 continues (one or two annotators) · C8–C11 code in parallel |
| mid–late Feb | Stages 6–7 → **Stage 8 audit** (second listener) → Stages 9–10 → **MyBAD complete** |

The field-recording track (`SEABAD_REBUILD_PLAN.md` SB-2b/SB-3) runs in parallel throughout and joins at Stage 9.
