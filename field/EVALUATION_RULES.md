# MyBAD-Field evaluation rules (v1, frozen before any scoring)

**Status:** v1, drafted 2026-12-20.
- **Freeze rule:** these rules must be committed, and the commit hash recorded below, **before any detector is scored on MyBAD-Field**.
- **Changes:** any later change gets a new version and is reported in the paper. It must never be made silently after seeing results.
- **Implementation:** `field_tools.py` implements these rules. The code and this document must agree.

Frozen at commit: `8f687a2` (2026-12-20). The rules as of that commit are v1.

Reviewer requests answered: R3-1 (same recordings, thresholds fixed beforehand, per-hour false triggers, proportion written, session-level uncertainty, event-matching rule, event-level recall) and R2-2 (continuous audio at realistic prevalence).

## 1. Audio
- 16 kHz, mono, PCM_16. Recordings made at other rates are converted with the MyBAD converter (`Stage3_download_and_convert.convert_to_flac`) by `field_tools.py ingest`.
- A **session** is one continuous recording period at one site on one device. Files split into chunks are joined in filename order, which must be time order (device firmware names chunks sequentially; rename handheld files if needed).
- **Calibration sessions** are listed in `sessions.csv` with `role=calibration`. They are never used in test metrics.

## 2. Windows
- **Primary:** 3.0 s windows, **stride 3.0 s** (non-overlapping), starting at 0 s of each session. This matches the deployment storage model, where one 3-s window is written per trigger.
- **Secondary (sensitivity analysis only):** stride 1.0 s. Not used for headline numbers.
- A final partial window shorter than 3.0 s is dropped.

## 3. Labels (from the event annotation)
Annotation labels:
- `bird`: a bird vocalisation audible at 16 kHz.
- `bird?`: possibly a bird.
- Anything else is ignored.

For each window, compute its overlap with every `bird` event and every `bird?` event:

| Condition | Window label |
|---|---|
| overlap with a `bird` event ≥ **0.25 s** | **positive** |
| no `bird` overlap ≥ 0.25 s, but any overlap (> 0 s) with a `bird` or `bird?` event | **ignored** (excluded from window metrics) |
| no overlap with any `bird` / `bird?` event | **negative** |

## 4. Metrics (per detector, per operating point)
- **Window recall** = triggered positive windows / positive windows.
- **False triggers per hour** = triggered negative windows / hours of session audio (all windows, including ignored).
- **Proportion of audio written** = triggered windows / all windows.
- **Deployment precision** = triggered positive windows / triggered non-ignored windows.
- **Event-level recall:** a `bird` event counts as detected if at least one triggered window overlaps it by **≥ min(0.25 s, event duration)**. `bird?` events are not scored.
- **Prevalence:** positive windows / non-ignored windows, reported per session.

## 5. Uncertainty
95% intervals by **cluster bootstrap over test sessions**: 2,000 resamples of sessions with replacement, recomputing each metric from pooled window counts, percentile interval. Seed 20261220.

## 6. Thresholds and baselines (fixed before scoring)
- **DrongoNet variants:** the threshold selected on the **MyBAD validation split** (recall floor as in the paper). Nothing is tuned on field data.
- **Goertzel trigger:** AudioMoth's documented default configuration. Record the firmware version and parameters here before scoring: `__________`.
- **Fixed duty-cycle schedule:** deterministic. Window *i* is written if `(i mod k) < m`, with `m/k` the nearest fraction (k ≤ 100) to DrongoNet-Micro's measured proportion written. Gives the "same storage" comparison.
- **Continuous recording:** every window is written.

## 7. Independence
- The annotator has not seen any detector output for the sessions they annotate.
- Annotation files are completed and their SHA-256 recorded (`field_tools.py freeze-labels`) before scoring.

## 8. Agreement
At least 10% of test hours (and at least 2 sessions) are annotated independently by a second annotator. Report:
- **Window-level Cohen's κ:** positive / negative, with ignored windows dropped.
- **Event-level F1:** events match if their onsets differ by ≤ 0.5 s.
