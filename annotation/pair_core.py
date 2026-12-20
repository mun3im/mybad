#!/usr/bin/env python3
"""
pair_core.py — GUI-free logic for the MyBAD pair annotator.

For each source recording the annotator keeps one bird-positive 3-second
window and, when the recording is long enough, one bird-free 3-second window
from the same file. A positive and a negative that share device, codec, gain,
recordist and site are the point of the exercise: they remove the source cues
that let a detector separate the classes without listening for birds
(SEABAD_REBUILD_PLAN.md, problems P1/P2).

Everything here is testable without Qt (see test_pair_core.py).

Sidecar format (`<audio>.txt`, Audacity label-track compatible):

    start<TAB>end<TAB>pos
    start<TAB>end<TAB>neg

A zero-length sidecar still means "rejected", and rows without a label (or
with the base tool's XC call type in the third column) read as positives, so
the vendored stage4_queue status model and older sidecars keep working.
"""

import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
from stage4_core import DISPLAY_HOP, SEGMENT_DURATION  # noqa: E402

# ── Pairing rules ────────────────────────────────────────────────────────────
# Minimum gap between a negative and the positive, and between a "tier 1"
# negative and any detected sound event. Keeps call tails and reverberation
# out of the bird-free window.
CLEARANCE_S = 0.5

# A negative is only offered when a positive, the clearance and a negative all
# fit: 3 s + 0.5 s + 3 s = 6.5 s. At 6.0 s no valid pair exists, and saving
# one would be refused. Shorter recordings give a positive only.
PAIR_MIN_DURATION = 2 * SEGMENT_DURATION + CLEARANCE_S

# Candidate grid for negative windows.
CANDIDATE_STEP_S = 0.25

# Windows quieter than this are treated as digital silence (trimmed or
# noise-gated uploads) and never offered as negatives.
RMS_FLOOR_DBFS = -70.0

# How many ranked negative candidates the annotator can cycle through.
MAX_NEG_CANDIDATES = 10

# Negative tiers. Tier 1 windows keep CLEARANCE_S from every detected sound
# event. Tier 2 windows contain or touch a detected event: the detector cannot
# tell a cicada from a bird, so these are offered (insects, frogs and wind are
# exactly the negatives the dataset lacks) but only after tier 1, and the
# annotator must judge by ear that the event is not a bird.
TIER_CLEAR = 1
TIER_HAS_EVENTS = 2

# Negative status recorded per file.
NEG_PENDING = "pending"                # proposed, not yet saved
NEG_ACCEPTED = "accepted"              # saved with a negative window
NEG_NONE = "none_valid"                # no bird-free window in this file
NEG_UNCERTAIN = "uncertain"            # possible faint bird: negative dropped
NEG_SHORT = "not_offered_short"        # recording shorter than PAIR_MIN_DURATION

POS, NEG = "pos", "neg"

# Annotation modes. Non-bird recordings (XC groups other than birds) give one
# negative window each, at the loudest sound, so the negative class contains
# the animal sounds most easily confused with birds.
MODE_BIRD, MODE_NONBIRD = "bird", "nonbird"
NONBIRD_GROUP_DIRS = ("grasshoppers", "frogs", "land_mammals", "bats")
NEG_NONBIRD = "nonbird_accepted"       # saved non-bird window (no bird audible)


def mode_for_path(path):
    """'nonbird' if any folder in `path` is a non-bird group folder, else 'bird'."""
    parts = os.path.normpath(path).split(os.sep)
    return MODE_NONBIRD if any(p in NONBIRD_GROUP_DIRS for p in parts) else MODE_BIRD


def loudest_window(y, sr, duration, step=None):
    """(start, end) of the 3-s window with the highest RMS, on a `step` grid.

    Fallback for non-bird files where the event detector finds nothing.
    """
    step = step or CANDIDATE_STEP_S
    seg = SEGMENT_DURATION
    if duration < seg or len(y) == 0:
        return None
    csum = np.concatenate(([0.0], np.cumsum(np.asarray(y, dtype=np.float64) ** 2)))
    n = len(y)
    best, best_t = -1.0, 0.0
    for t in np.arange(0.0, duration - seg + 1e-9, step):
        a = min(n, int(round(t * sr)))
        b = min(n, max(a + 1, int(round((t + seg) * sr))))
        ms = (csum[b] - csum[a]) / (b - a)
        if ms > best:
            best, best_t = ms, float(t)
    return (best_t, best_t + seg)


# ── Geometry ─────────────────────────────────────────────────────────────────
def gap_between(a, b):
    """Seconds between two (start, end) intervals; negative if they overlap."""
    return max(b[0] - a[1], a[0] - b[1])


def min_event_clearance(window, events):
    """Smallest gap from `window` to any detected event (inf if none).

    `events` are (start, end, ...) tuples as returned by detect_sound_blobs.
    """
    if not events:
        return math.inf
    return min(gap_between(window, (ev[0], ev[1])) for ev in events)


# ── Levels ───────────────────────────────────────────────────────────────────
def _db(x):
    return 20.0 * math.log10(max(float(x), 1e-12))


def window_levels_dbfs(y, sr, start, end):
    """(RMS dBFS, peak dBFS) of y[start:end] for float audio in [-1, 1]."""
    a, b = max(0, int(round(start * sr))), min(len(y), int(round(end * sr)))
    if b <= a:
        return -math.inf, -math.inf
    seg = np.asarray(y[a:b], dtype=np.float64)
    return _db(np.sqrt(np.mean(seg ** 2))), _db(np.max(np.abs(seg)))


def estimate_bandwidth_hz(S_db_full, freqs_full, drop_db=50.0):
    """Highest frequency whose long-term level is within `drop_db` of the peak.

    A heuristic for the effective bandwidth of the upload: MP3 encoders
    low-pass hard (often at 11, 16 or 19 kHz), so the long-term spectrum falls
    off a cliff there. Logged per clip so the codec-confound check (SB-5a) can
    compare positives and negatives.
    """
    if S_db_full is None or S_db_full.size == 0:
        return float("nan")
    power = 10.0 ** (np.asarray(S_db_full, dtype=np.float64) / 10.0)
    spectrum = 10.0 * np.log10(np.maximum(power.mean(axis=1), 1e-20))
    above = np.where(spectrum >= spectrum.max() - drop_db)[0]
    return float(freqs_full[above[-1]]) if above.size else float("nan")


# ── Candidates ───────────────────────────────────────────────────────────────
def rank_positive_candidates(segments, S_db_full, sr):
    """Detected 3-s segments ordered by in-window spectral power, loudest first.

    S_db_full is the display spectrogram (above FREQ_MIN, so low-frequency
    rumble does not count). The loudest detected event is usually the focal
    bird, which is the right default positive for a focal XC recording.
    """
    if not segments:
        return []
    power = 10.0 ** (np.asarray(S_db_full, dtype=np.float64) / 10.0)
    frame_power = power.mean(axis=0)
    n = frame_power.shape[0]

    def score(seg):
        a = max(0, int(seg[0] * sr / DISPLAY_HOP))
        b = min(n, max(a + 1, int(seg[1] * sr / DISPLAY_HOP)))
        return float(frame_power[a:b].mean()) if b > a else 0.0

    return sorted((tuple(s) for s in segments), key=score, reverse=True)


def propose_negative_candidates(y, sr, duration, events, pos,
                                clearance=CLEARANCE_S, step=CANDIDATE_STEP_S,
                                rms_floor=RMS_FLOOR_DBFS,
                                limit=MAX_NEG_CANDIDATES):
    """Ranked, non-overlapping 3-s bird-free candidates from the same file.

    Rules (SEABAD_REBUILD_PLAN.md §3a):
      * only for recordings of at least PAIR_MIN_DURATION;
      * at least `clearance` seconds from the positive window;
      * never quieter than `rms_floor` (digital silence);
      * tier 1 (clear of every detected event by `clearance`) before tier 2;
      * within a tier, LOUDEST first. Ranking by quietness would build a
        negative class of gaps between calls and teach the model that loud
        means bird, which is the loudness confound this design must avoid.

    Returns dicts: start, end, tier, rms_dbfs, event_clearance.
    """
    if duration < PAIR_MIN_DURATION or len(y) == 0:
        return []
    seg = SEGMENT_DURATION
    last = duration - seg
    starts = list(np.arange(0.0, last + 1e-9, step))
    if not starts or abs(starts[-1] - last) > 1e-6:
        starts.append(last)

    # Running sum of squares makes each window's RMS O(1).
    csum = np.concatenate(([0.0], np.cumsum(np.asarray(y, dtype=np.float64) ** 2)))
    n = len(y)

    scored = []
    for t in starts:
        w = (float(t), float(t) + seg)
        if pos is not None and gap_between(w, pos) < clearance:
            continue
        a = min(n, max(0, int(round(w[0] * sr))))
        b = min(n, max(a + 1, int(round(w[1] * sr))))
        rms_db = _db(math.sqrt(max((csum[b] - csum[a]) / (b - a), 0.0)))
        if rms_db < rms_floor:
            continue
        ev_clear = min_event_clearance(w, events)
        tier = TIER_CLEAR if ev_clear >= clearance else TIER_HAS_EVENTS
        scored.append({"start": w[0], "end": w[1], "tier": tier,
                       "rms_dbfs": rms_db, "event_clearance": ev_clear})

    scored.sort(key=lambda c: (c["tier"], -c["rms_dbfs"], c["start"]))

    picked = []
    for c in scored:
        if all(gap_between((c["start"], c["end"]), (p["start"], p["end"])) >= 0
               for p in picked):
            picked.append(c)
            if len(picked) >= limit:
                break
    return picked


# ── Sidecar I/O ──────────────────────────────────────────────────────────────
def read_pair_sidecar(txt_path):
    """[(start, end, label)] from a sidecar. Unknown labels read as 'pos'."""
    rows = []
    try:
        with open(txt_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                label = parts[2].strip().lower() if len(parts) > 2 else POS
                rows.append((float(parts[0]), float(parts[1]),
                             NEG if label == NEG else POS))
    except OSError:
        pass
    return rows


def write_pair_sidecar(txt_path, pos, neg):
    """Write the labelled pair, in time order. Both None writes a rejection."""
    rows = [(w, lab) for w, lab in ((pos, POS), (neg, NEG)) if w is not None]
    rows.sort(key=lambda r: r[0][0])
    with open(txt_path, "w") as f:
        for (start, end), lab in rows:
            f.write(f"{start:.6f}\t{end:.6f}\t{lab}\n")


def pair_counts_in_dir(folder):
    """(positives, negatives) saved in `folder`'s sidecars, non-recursive."""
    n_pos = n_neg = 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 0, 0
    for fn in names:
        # Live sidecars only; '<name>.txt.bak' copies hold superseded rows.
        if fn.endswith(".txt") and ".txt." not in fn:
            for _s, _e, lab in read_pair_sidecar(os.path.join(folder, fn)):
                if lab == NEG:
                    n_neg += 1
                else:
                    n_pos += 1
    return n_pos, n_neg


# ── Annotation log ───────────────────────────────────────────────────────────
LOG_FIELDS = [
    "timestamp", "annotator", "tool_version", "path", "xc_id", "species",
    "sr", "duration_s", "decision",
    "pos_start", "pos_end", "pos_rms_dbfs", "pos_peak_dbfs",
    "neg_status", "neg_start", "neg_end", "neg_tier", "neg_rms_dbfs",
    "neg_peak_dbfs", "neg_event_clearance_s", "pos_neg_gap_s",
    "n_neg_candidates", "bandwidth_hz",
]


def xc_id_from_path(path):
    """'xc796681' from '.../xc796681_B.flac', else ''."""
    stem = os.path.splitext(os.path.basename(path))[0]
    head = stem.split("_")[0]
    return head if head.startswith("xc") and head[2:].isdigit() else ""


def append_log_row(log_path, row):
    """Append one row to the annotation log, writing the header if new.

    The log is append-only, so a revised file simply gets a later row; use
    load_latest_log() to read the current decision per file.
    """
    new = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in LOG_FIELDS})


def load_latest_log(log_path):
    """{path: row} keeping each file's most recent row."""
    latest = {}
    try:
        with open(log_path, newline="") as f:
            for row in csv.DictReader(f):
                latest[row["path"]] = row
    except OSError:
        pass
    return latest


def fmt(x, nd=3):
    """Number for the log: rounded, blank for None/inf/nan."""
    if x is None:
        return ""
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    if math.isinf(xf) or math.isnan(xf):
        return ""
    return round(xf, nd)
