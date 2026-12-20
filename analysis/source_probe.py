#!/usr/bin/env python3
"""
source_probe.py — how much of a BAD dataset's label can be predicted from cues
that should NOT carry bird information? (MyBAD paper, "How much did source
cues explain?"; Avian Research response R2-1; SEABAD_REBUILD_PLAN.md SB-5a)

For every clip (16 kHz mono, 3 s) it computes four feature groups:
  LEVEL  overall level: RMS, peak, crest factor, noise floor (10th-percentile
         frame energy), dynamic range (90th - 10th percentile frame energy)
  LOW    the band below 500 Hz (mel-band means/SDs) and DC offset; birds
         rarely vocalise there, recording equipment and background do
  CODEC  traces of compression and band-limiting: 95% spectral roll-off,
         energy 7-8 kHz relative to 2-4 kHz, spectral flatness 6-8 kHz,
         fraction of near-empty frames above 7.5 kHz
  BG     background only: mean mel spectrum of the quietest 10% of frames
         (almost always between calls, so it reflects recorder, site and
         codec rather than birds); the cleanest test of source cues
  FULL   all 64 mel-band means/SDs (reference: includes the bird band)

and reports cross-validated AUCs (5-fold, gradient boosting) for:
  * label   ~ LEVEL, LOW, CODEC, LEVEL+LOW+CODEC ("non-bird cues"), FULL
  * positives only: original codec (e.g. MP3 vs WAV) ~ CODEC, non-bird cues
  * negatives only: source corpus ~ non-bird cues (macro one-vs-rest AUC)
  * label ~ non-bird cues, positives vs each negative source separately

High AUC from non-bird cues means the classes differ in recording source,
not only in birds: a model can score well without listening for birds.
Caveat: LOW and LEVEL are not perfectly bird-free (some birds call below
500 Hz; bird windows were chosen for loudness), so they bound the effect
from above; the comparison between datasets is the informative part.

Input: a manifest CSV with columns path,label(1/0),source[,codec].
  python source_probe.py seabad-manifest --out <csv>     # build SEABAD's
  python source_probe.py run --manifest <csv> --name SEABAD
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

SR, N_FFT, HOP, N_MELS = 16000, 1024, 256, 64
OUT_DIR = "/Volumes/Evo/MyBAD/metadata/analysis"


# ── Features ─────────────────────────────────────────────────────────────────
def clip_features(path):
    import librosa
    import soundfile as sf
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    except Exception:                                    # noqa: BLE001
        return None
    eps = 1e-12
    f = {}
    # LEVEL
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    frame_e = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    fe_db = 20 * np.log10(frame_e + eps)
    f["lvl_rms_db"] = 20 * np.log10(rms + eps)
    f["lvl_peak_db"] = 20 * np.log10(peak + eps)
    f["lvl_crest_db"] = f["lvl_peak_db"] - f["lvl_rms_db"]
    f["lvl_floor_db"] = float(np.percentile(fe_db, 10))
    f["lvl_range_db"] = float(np.percentile(fe_db, 90) - np.percentile(fe_db, 10))
    # Spectra
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    M = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=N_MELS, fmin=0, fmax=SR / 2)
    M_db = 10 * np.log10(M + eps)                         # absolute dB: levels preserved
    centres = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=0, fmax=SR / 2)[1:-1]
    for i in range(N_MELS):
        f[f"full_m{i:02d}_mean"] = float(M_db[i].mean())
        f[f"full_m{i:02d}_std"] = float(M_db[i].std())
    # BG: spectrum of the quietest 10% of frames
    frame_tot = M.sum(axis=0)
    quiet = frame_tot <= np.percentile(frame_tot, 10)
    for i in range(N_MELS):
        f[f"bg_m{i:02d}"] = float(M_db[i, quiet].mean())
    # LOW
    for i in np.where(centres < 500)[0]:
        f[f"low_m{i:02d}_mean"] = float(M_db[i].mean())
        f[f"low_m{i:02d}_std"] = float(M_db[i].std())
    f["low_dc"] = float(np.mean(y))
    f["low_sub60_db"] = float(10 * np.log10(S[freqs < 60].sum(axis=0).mean() + eps))
    # CODEC
    roll = librosa.feature.spectral_rolloff(S=S, sr=SR, roll_percent=0.95)[0]
    f["codec_roll95_mean"], f["codec_roll95_std"] = float(roll.mean()), float(roll.std())
    hi = S[(freqs >= 7000) & (freqs < 8000)].sum(axis=0)
    mid = S[(freqs >= 2000) & (freqs < 4000)].sum(axis=0)
    f["codec_hi_vs_mid_db"] = float(10 * np.log10(hi.mean() + eps) - 10 * np.log10(mid.mean() + eps))
    band = S[(freqs >= 6000) & (freqs < 8000)] + eps
    flat = np.exp(np.mean(np.log(band), axis=0)) / np.mean(band, axis=0)
    f["codec_flat_6_8k"] = float(flat.mean())
    top = S[freqs >= 7500].sum(axis=0)
    total = S.sum(axis=0) + eps
    f["codec_empty_top_frac"] = float(np.mean(top / total < 1e-6))
    return f


def extract(manifest, cache, workers):
    done = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=["path"])
    todo = manifest[~manifest["path"].isin(set(done["path"]))]
    print(f"features: {len(done):,} cached, {len(todo):,} to compute ({workers} workers)", flush=True)
    rows = []
    if len(todo):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (p, f) in enumerate(zip(todo["path"], ex.map(clip_features, todo["path"], chunksize=64)), 1):
                if f is not None:
                    rows.append({"path": p, **f})
                if i % 5000 == 0:
                    print(f"  {i:,}/{len(todo):,}", flush=True)
        new = pd.DataFrame(rows)
        done = pd.concat([done, new], ignore_index=True) if len(done) else new
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        done.to_csv(cache, index=False)
    return manifest.merge(done, on="path", how="inner")


# ── Probes ───────────────────────────────────────────────────────────────────
def cv_auc(X, y, seed=42, multiclass=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y)
    aucs = []
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])
        if multiclass:
            aucs.append(roc_auc_score(y[te], p, multi_class="ovr", average="macro", labels=clf.classes_))
        else:
            aucs.append(roc_auc_score(y[te], p[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def run_probes(df):
    groups = {g: [c for c in df.columns if c.startswith(g + "_")] for g in ("lvl", "low", "codec", "bg", "full")}
    nonbird = groups["lvl"] + groups["low"] + groups["codec"]
    res = []

    def add(name, cols, sub, target, multiclass=False):
        X = sub[cols].to_numpy(dtype=np.float64)
        m, s = cv_auc(X, sub[target].to_numpy(), multiclass=multiclass)
        res.append({"probe": name, "n": len(sub), "features": len(cols), "auc_mean": round(m, 4), "auc_sd": round(s, 4)})
        print(f"  {name:<58} AUC {m:.3f} ± {s:.3f}  (n={len(sub):,})", flush=True)

    print("label probes:")
    add("label ~ LEVEL", groups["lvl"], df, "label")
    add("label ~ LOW (<500 Hz, DC)", groups["low"], df, "label")
    add("label ~ CODEC", groups["codec"], df, "label")
    add("label ~ non-bird cues (LEVEL+LOW+CODEC)", nonbird, df, "label")
    add("label ~ BACKGROUND (quietest 10% frames)", groups["bg"], df, "label")
    add("label ~ FULL spectrum (reference)", groups["full"], df, "label")
    pos = df[df["label"] == 1]
    if "codec" in df.columns and pos["codec"].nunique() > 1:
        pc = pos[pos["codec"].isin(pos["codec"].value_counts().index[:2])].copy()
        top = pc["codec"].value_counts().index[0]
        pc["is_top"] = (pc["codec"] == top).astype(int)
        print(f"positives only: original codec ({top} vs {[c for c in pc['codec'].unique() if c != top][0]}):")
        add(f"positives: codec ~ CODEC", groups["codec"], pc, "is_top")
        add(f"positives: codec ~ non-bird cues", nonbird, pc, "is_top")
    neg = df[df["label"] == 0]
    if neg["source"].nunique() > 1:
        print("negatives only: source corpus (macro one-vs-rest):")
        add("negatives: source ~ non-bird cues", nonbird, neg, "source", multiclass=True)
        print("label ~ non-bird cues, positives vs each negative source:")
        for src in sorted(neg["source"].unique()):
            sub = pd.concat([pos.sample(min(len(pos), 3 * (neg["source"] == src).sum()), random_state=1),
                             neg[neg["source"] == src]])
            add(f"  positives vs {src}", nonbird, sub, "label")
    return pd.DataFrame(res)


# ── Manifests ────────────────────────────────────────────────────────────────
def seabad_manifest(out, root="/Volumes/Evo/SEABAD",
                    meta="/Volumes/Evo/old_datasets/SEABAD_dev/metadata/Stage1out_xc_bird_metadata.csv"):
    m = pd.read_csv(meta, low_memory=False, usecols=["id", "file-name"])
    m["codec"] = m["file-name"].astype(str).str.extract(r"\.(\w+)$")[0].str.lower()
    codec = dict(zip(pd.to_numeric(m["id"], errors="coerce"), m["codec"]))
    rows = []
    for fn in sorted(os.listdir(os.path.join(root, "positive"))):
        if fn.endswith(".wav"):
            mm = re.match(r"xc(\d+)_", fn)
            rows.append({"path": os.path.join(root, "positive", fn), "label": 1, "source": "xeno-canto",
                         "codec": codec.get(int(mm.group(1)), "unknown") if mm else "unknown"})
    for fn in sorted(os.listdir(os.path.join(root, "negative"))):
        if fn.endswith(".wav"):
            rows.append({"path": os.path.join(root, "negative", fn), "label": 0,
                         "source": fn.split("-")[0], "codec": "wav"})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df):,} clips -> {out}\n{df.groupby(['label', 'source']).size().to_string()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["seabad-manifest", "run"])
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "seabad_manifest.csv"))
    ap.add_argument("--manifest", default=os.path.join(OUT_DIR, "seabad_manifest.csv"))
    ap.add_argument("--name", default="SEABAD")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None, help="stratified subsample per label (quick runs)")
    args = ap.parse_args(argv)
    if args.command == "seabad-manifest":
        seabad_manifest(args.out)
        return
    man = pd.read_csv(args.manifest)
    if args.limit:
        man = man.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), args.limit), random_state=0))
    slug = re.sub(r"\W+", "_", args.name.lower())
    df = extract(man, os.path.join(OUT_DIR, f"{slug}_features.csv"), args.workers)
    print(f"\n{args.name}: {len(df):,} clips with features")
    res = run_probes(df)
    res.insert(0, "dataset", args.name)
    stamp = datetime.now().isoformat(timespec="seconds")
    res.to_csv(os.path.join(OUT_DIR, f"{slug}_source_probe.csv"), index=False)
    with open(os.path.join(OUT_DIR, f"{slug}_source_probe.json"), "w") as f:
        json.dump({"dataset": args.name, "built": stamp, "n_clips": len(df),
                   "results": res.to_dict("records")}, f, indent=2)
    print(f"\nsaved {slug}_source_probe.csv/.json in {OUT_DIR}")


if __name__ == "__main__":
    main()
