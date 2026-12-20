#!/usr/bin/env python3
"""
field_tools.py — MyBAD-Field: ingest sessions, freeze labels, score detectors.

Implements EVALUATION_RULES.md (v1). If this code and that document
disagree, fix one of them before scoring anything.

  ingest         raw session files -> one 16 kHz mono PCM_16 FLAC per session
  freeze-labels  record SHA-256 of every label file (refuses silent changes)
  windows        per-window labels for a session (inspection)
  score          detector metrics on test sessions, cluster-bootstrap CIs
  agreement      window kappa and event F1 between two annotators

Detector output for `score` is a CSV with columns
  session_id, window_start, triggered        (0/1, threshold already applied)
one row per 3-s window; windows missing from the file count as not triggered.
"""

import argparse
import hashlib
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "positive-label-curation"))

FIELD_ROOT = "/Volumes/Evo/MyBAD/field"
SR = 16000
WIN, STRIDE_PRIMARY = 3.0, 3.0
POS_OVERLAP = 0.25            # s of overlap with a `bird` event -> positive
ONSET_TOL = 0.5               # s, event matching between annotators
BOOT_N, BOOT_SEED = 2000, 20261220
AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ── Ingest ───────────────────────────────────────────────────────────────────
def ingest(sessions_csv, root):
    import soundfile as sf
    from Stage3_download_and_convert import convert_to_flac

    sessions = pd.read_csv(sessions_csv, dtype=str).fillna("")
    out_dir = os.path.join(root, "sessions")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for s in sessions.itertuples():
        if "example row" in s.notes:
            continue
        out = os.path.join(out_dir, f"{s.session_id}.flac")
        raw_dir = s.raw_dir or os.path.join(root, "raw", s.session_id)
        files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(AUDIO_EXT))
        if not files:
            print(f"  {s.session_id}: no audio in {raw_dir}")
            continue
        if not os.path.exists(out):
            parts = []
            for fn in files:                         # filename order = time order on device
                tmp = out + f".{len(parts)}.tmp.flac"
                ok, err = convert_to_flac(os.path.join(raw_dir, fn), tmp)
                if not ok:
                    raise RuntimeError(f"{s.session_id}/{fn}: {err}")
                y, _ = sf.read(tmp, dtype="int16")
                parts.append(y)
                os.remove(tmp)
            sf.write(out + ".tmp", np.concatenate(parts), SR, format="FLAC", subtype="PCM_16")
            os.replace(out + ".tmp", out)
        info = sf.info(out)
        rows.append({"session_id": s.session_id, "role": s.role, "n_raw_files": len(files),
                     "duration_s": round(info.duration, 3), "sha256": sha256(out)})
        print(f"  {s.session_id}: {len(files)} file(s) -> {info.duration / 3600:.2f} h")
    pd.DataFrame(rows).to_csv(os.path.join(root, "sessions_manifest.csv"), index=False)


# ── Labels ───────────────────────────────────────────────────────────────────
def read_labels(path):
    """Audacity label export: start<TAB>end<TAB>label; spectral lines start with '\\'."""
    ev = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("\\"):
                continue
            a, b, lab = (line.rstrip("\n").split("\t") + [""])[:3]
            lab = lab.strip().lower()
            if lab in ("bird", "bird?"):
                ev.append((float(a), float(b), lab))
    return sorted(ev)


def freeze_labels(root):
    lab_dir = os.path.join(root, "labels")
    reg_path = os.path.join(lab_dir, "FROZEN.csv")
    reg = pd.read_csv(reg_path) if os.path.exists(reg_path) else pd.DataFrame(columns=["file", "sha256", "frozen_at"])
    known = dict(zip(reg["file"], reg["sha256"]))
    new, changed = [], []
    for fn in sorted(os.listdir(lab_dir)):
        if not fn.endswith(".txt"):
            continue
        h = sha256(os.path.join(lab_dir, fn))
        if fn not in known:
            new.append({"file": fn, "sha256": h, "frozen_at": datetime.now().isoformat(timespec="seconds")})
        elif known[fn] != h:
            changed.append(fn)
    if changed:
        print("REFUSED: frozen label files have changed (revise as a new versioned file instead):")
        for fn in changed:
            print(f"  {fn}")
        sys.exit(1)
    if new:
        pd.concat([reg, pd.DataFrame(new)], ignore_index=True).to_csv(reg_path, index=False)
    print(f"{len(new)} newly frozen, {len(known)} already frozen")


def window_labels(duration, events, win=WIN, stride=STRIDE_PRIMARY):
    """Starts and labels (1 positive, 0 negative, -1 ignored) per EVALUATION_RULES §2-3."""
    starts = np.arange(0.0, duration - win + 1e-9, stride)
    lab = np.zeros(len(starts), dtype=int)
    for i, t0 in enumerate(starts):
        t1 = t0 + win
        best_bird, any_overlap = 0.0, False
        for a, b, kind in events:
            ov = min(t1, b) - max(t0, a)
            if ov > 0:
                any_overlap = True
                if kind == "bird":
                    best_bird = max(best_bird, ov)
        lab[i] = 1 if best_bird >= POS_OVERLAP else (-1 if any_overlap else 0)
    return starts, lab


# ── Scoring ──────────────────────────────────────────────────────────────────
def session_counts(starts, lab, trig, events, win=WIN):
    trig = np.asarray(trig, dtype=bool)
    birds = [(a, b) for a, b, k in events if k == "bird"]
    ev_hit = 0
    for a, b in birds:
        need = min(POS_OVERLAP, b - a)
        ov = np.minimum(starts + win, b) - np.maximum(starts, a)
        ev_hit += int(np.any(trig & (ov >= need - 1e-9) & (ov > 0)))
    return {"n_win": len(lab), "hours": len(lab) * win / 3600,   # stride == win for primary
            "pos": int(np.sum(lab == 1)), "neg": int(np.sum(lab == 0)),
            "tp": int(np.sum(trig & (lab == 1))), "fp": int(np.sum(trig & (lab == 0))),
            "trig": int(np.sum(trig)), "trig_scored": int(np.sum(trig & (lab >= 0))),
            "events": len(birds), "events_hit": ev_hit}


def metrics(c):
    d = lambda a, b: a / b if b else float("nan")
    return {"window_recall": d(c["tp"], c["pos"]), "false_triggers_per_h": d(c["fp"], c["hours"]),
            "prop_written": d(c["trig"], c["n_win"]), "deploy_precision": d(c["tp"], c["trig_scored"]),
            "event_recall": d(c["events_hit"], c["events"]), "prevalence": d(c["pos"], c["pos"] + c["neg"])}


def bootstrap(per_session, n=BOOT_N, seed=BOOT_SEED):
    df = pd.DataFrame(per_session)
    point = metrics(df.sum(numeric_only=True))
    rng = np.random.default_rng(seed)
    boots = [metrics(df.iloc[rng.integers(0, len(df), len(df))].sum(numeric_only=True)) for _ in range(n)]
    b = pd.DataFrame(boots)
    return {k: (v, float(np.nanpercentile(b[k], 2.5)), float(np.nanpercentile(b[k], 97.5))) for k, v in point.items()}


def score(root, detections_csv, annotator):
    man = pd.read_csv(os.path.join(root, "sessions_manifest.csv"))
    man = man[man["role"] == "test"]
    det = pd.read_csv(detections_csv)
    per = []
    for s in man.itertuples():
        lab_path = os.path.join(root, "labels", f"{s.session_id}__{annotator}.txt")
        if not os.path.exists(lab_path):
            print(f"  {s.session_id}: no labels by {annotator}, skipped")
            continue
        ev = read_labels(lab_path)
        starts, lab = window_labels(s.duration_s, ev)
        d = det[det["session_id"] == s.session_id]
        on = set(np.round(d.loc[d["triggered"] == 1, "window_start"].to_numpy(float), 3))
        trig = np.array([round(t, 3) in on for t in starts])
        per.append({"session_id": s.session_id, **session_counts(starts, lab, trig, ev)})
    res = bootstrap([{k: v for k, v in p.items() if k != "session_id"} for p in per])
    print(f"{len(per)} test sessions, {sum(p['hours'] for p in per):.2f} h")
    for k, (v, lo, hi) in res.items():
        print(f"  {k:<22} {v:8.3f}  [{lo:.3f}, {hi:.3f}]")
    return per, res


# ── Agreement ────────────────────────────────────────────────────────────────
def agreement(duration, ev_a, ev_b):
    _, la = window_labels(duration, ev_a)
    _, lb = window_labels(duration, ev_b)
    keep = (la >= 0) & (lb >= 0)
    a, b = la[keep], lb[keep]
    po = np.mean(a == b) if len(a) else float("nan")
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)) if len(a) else float("nan")
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    on_a = [x[0] for x in ev_a if x[2] == "bird"]
    on_b = [x[0] for x in ev_b if x[2] == "bird"]
    used, tp = set(), 0
    for t in on_a:                                   # greedy one-to-one matching
        j = min((j for j in range(len(on_b)) if j not in used and abs(on_b[j] - t) <= ONSET_TOL),
                key=lambda j: abs(on_b[j] - t), default=None)
        if j is not None:
            used.add(j); tp += 1
    f1 = 2 * tp / (len(on_a) + len(on_b)) if (on_a or on_b) else float("nan")
    return {"windows": int(keep.sum()), "kappa": float(kappa), "event_f1": float(f1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ingest", "freeze-labels", "windows", "score", "agreement"])
    ap.add_argument("--root", default=FIELD_ROOT)
    ap.add_argument("--sessions", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions.csv"))
    ap.add_argument("--session")
    ap.add_argument("--annotator")
    ap.add_argument("--annotator2")
    ap.add_argument("--detections")
    args = ap.parse_args(argv)
    if args.command == "ingest":
        ingest(args.sessions, args.root)
    elif args.command == "freeze-labels":
        freeze_labels(args.root)
    elif args.command == "score":
        score(args.root, args.detections, args.annotator)
    else:
        man = pd.read_csv(os.path.join(args.root, "sessions_manifest.csv")).set_index("session_id")
        dur = float(man.loc[args.session, "duration_s"])
        lab = lambda who: read_labels(os.path.join(args.root, "labels", f"{args.session}__{who}.txt"))
        if args.command == "windows":
            starts, l = window_labels(dur, lab(args.annotator))
            print(pd.Series(l).map({1: "positive", 0: "negative", -1: "ignored"}).value_counts().to_string())
        else:
            print(agreement(dur, lab(args.annotator), lab(args.annotator2)))


if __name__ == "__main__":
    main()
