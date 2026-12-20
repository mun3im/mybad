#!/usr/bin/env python3
"""
Stage4b_build_annotation_queues.py

Build the annotation queue for the MyBAD pair annotator
(annotation/StageA_pair_annotate_qt.py --list ...).

Order is ROUND-ROBIN BY SPECIES: round 1 takes the best recording of every
species, round 2 the second best, and so on. Annotation is budgeted and may stop
early, and wherever it stops the annotated set is as species-balanced as the
pool allows.

Within a species, recordings are ranked:
  1. can pair (duration >= PAIR_MIN_DURATION, 6.5 s) first: with 1:1 class
     balance (BUILD_PLAN.md, B3) the number of same-recording negatives caps
     the dataset size, and only these recordings can supply one;
  2. tier (1 = Malaysia, 2 = region, 3 = anywhere);
  3. Xeno-Canto quality A > B > C > D > E > unrated;
  4. xc id (deterministic tie-break).

Recordings under 3.0 s (decoded length) and ND-licensed recordings are excluded.

Outputs in <out>/:
  birds_<target>.txt      the first <target> files (one path per line)
  birds_reserve.txt       the next <reserve> files, for rejects
  birds_queue.csv         every eligible file with rank, round and ranking keys
  birds_queue_report.txt  counts, coverage, estimates, code commit

Non-birds (--kind nonbirds): reads the Stage 3b download table, round-robins
over (group, species), Malaysian recordings first, then quality; queues every
file (non-birds are few) to nonbirds_all.txt.

Usage:
  python Stage4b_build_annotation_queues.py                 # birds, defaults below
  python Stage4b_build_annotation_queues.py --target 15000 --reserve-frac 0.2
  python Stage4b_build_annotation_queues.py --kind nonbirds
"""

import argparse
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime

import pandas as pd
import soundfile as sf

import config

PAIR_MIN_DURATION = 6.5          # 3 s + 0.5 s clearance + 3 s (annotation/pair_core.py)
MIN_DURATION = 3.0
QUALITY_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
SECONDS_PER_FILE = 15.0          # annotation-time estimate for the report

FILE_RE = re.compile(r"^xc(\d+)_([A-Za-z-]*)\.(flac|wav|mp3|ogg|m4a)$", re.IGNORECASE)


def git_commit():
    try:
        out = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                              "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                                "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def scan_audio(audio_dir):
    """{xc_id: path} for every audio file under audio_dir/<Species>/."""
    found = {}
    for root, _dirs, files in os.walk(audio_dir):
        for fn in files:
            m = FILE_RE.match(fn)
            if m:
                found[int(m.group(1))] = os.path.join(root, fn)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default=os.path.join(config.METADATA_DIR, "v0_import",
                                                       "Stage1out_xc_bird_metadata.csv"))
    ap.add_argument("--audio", default=os.path.join(config.DATASET_ROOT, "audio", "birds"))
    ap.add_argument("--out", default=os.path.join(config.METADATA_DIR, "queues"))
    ap.add_argument("--target", type=int, default=15000)
    ap.add_argument("--reserve-frac", type=float, default=0.2)
    ap.add_argument("--kind", choices=["birds", "nonbirds"], default="birds")
    ap.add_argument("--shards", type=int, default=1,
                    help="Also split the target and reserve into N interleaved shards, one per "
                         "annotator; each shard stays species-balanced")
    ap.add_argument("--downloads", default=config.STAGE3B_OUTPUT_CSV,
                    help="Stage 3b table (non-birds)")
    args = ap.parse_args()
    if args.kind == "nonbirds":
        build_nonbird_queue(args)
        return

    meta = pd.read_csv(args.metadata, low_memory=False)
    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id"]).drop_duplicates("id").set_index("id")
    files = scan_audio(args.audio)
    print(f"metadata rows: {len(meta):,}   audio files: {len(files):,}")

    rows, skipped = [], defaultdict(int)
    for i, (xc_id, path) in enumerate(sorted(files.items())):
        if i and i % 5000 == 0:
            print(f"  checked {i:,} files …", flush=True)
        if xc_id not in meta.index:
            skipped["no_metadata"] += 1
            continue
        m = meta.loc[xc_id]
        if config.EXCLUDED_LICENSE_TOKEN in str(m.get("lic", "")).lower():
            skipped["nd_licence"] += 1
            continue
        try:
            info = sf.info(path)
            dur = info.frames / info.samplerate
        except Exception:                                   # noqa: BLE001
            skipped["unreadable"] += 1
            continue
        if dur < MIN_DURATION:
            skipped["under_3s"] += 1
            continue
        tier = pd.to_numeric(m.get("tier"), errors="coerce")
        rows.append({
            "xc_id": xc_id, "path": path,
            "species": os.path.basename(os.path.dirname(path)),
            "sci": f"{m.get('gen', '')} {m.get('sp', '')}".strip(),
            "duration_s": round(dur, 3), "samplerate": info.samplerate,
            "can_pair": dur >= PAIR_MIN_DURATION,
            "tier": int(tier) if pd.notna(tier) else 9,
            "q": str(m.get("q", "")).strip().upper(),
            "cnt": m.get("cnt", ""), "rec": m.get("rec", ""), "lic": m.get("lic", ""),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("No eligible files found.")

    df["q_rank"] = df["q"].map(QUALITY_ORDER).fillna(9).astype(int)
    df = df.sort_values(["species", "can_pair", "tier", "q_rank", "xc_id"],
                        ascending=[True, False, True, True, True])
    df["round"] = df.groupby("species").cumcount() + 1
    df = df.sort_values(["round", "species"]).reset_index(drop=True)
    df["rank"] = df.index + 1

    n_target = min(args.target, len(df))
    n_reserve = min(int(round(args.target * args.reserve_frac)), len(df) - n_target)
    os.makedirs(args.out, exist_ok=True)
    tgt_path = os.path.join(args.out, f"birds_{n_target // 1000}k.txt" if n_target % 1000 == 0
                            else f"birds_{n_target}.txt")
    res_path = os.path.join(args.out, "birds_reserve.txt")
    csv_path = os.path.join(args.out, "birds_queue.csv")
    rep_path = os.path.join(args.out, "birds_queue_report.txt")

    commit = git_commit()
    stamp = datetime.now().isoformat(timespec="seconds")
    header = f"# MyBAD bird annotation queue, built {stamp}, code {commit}\n"
    with open(tgt_path, "w") as f:
        f.write(header + "\n".join(df["path"].iloc[:n_target]) + "\n")
    with open(res_path, "w") as f:
        f.write(header.replace("queue", "RESERVE queue") +
                "\n".join(df["path"].iloc[n_target:n_target + n_reserve]) + "\n")
    df.drop(columns=["q_rank"]).to_csv(csv_path, index=False)
    shard_paths = []
    if args.shards > 1:
        # Rank r goes to shard (r-1) mod N: every shard takes every N-th file of the
        # round-robin order, so each stays balanced across species.
        for name, block in ((os.path.splitext(tgt_path)[0], df.iloc[:n_target]),
                            (os.path.splitext(res_path)[0], df.iloc[n_target:n_target + n_reserve])):
            for k in range(args.shards):
                sp = f"{name}.shard{k + 1}of{args.shards}.txt"
                with open(sp, "w") as f:
                    f.write(header.replace("queue", f"queue shard {k + 1}/{args.shards}") +
                            "\n".join(block["path"].iloc[k::args.shards]) + "\n")
                shard_paths.append(sp)

    tgt = df.iloc[:n_target]
    rounds_complete = int((tgt.groupby("species")["round"].max()
                           == df.groupby("species")["round"].max()).sum())
    lines = [
        f"MyBAD bird annotation queue — {stamp}",
        f"code commit: {commit}",
        f"metadata: {args.metadata}",
        f"audio:    {args.audio}",
        "",
        f"eligible files: {len(df):,}   skipped: {dict(skipped) or 'none'}",
        f"species: {df['species'].nunique():,}   max recordings per species: {df.groupby('species').size().max()}",
        f"can pair (>= {PAIR_MIN_DURATION} s): {int(df['can_pair'].sum()):,} of {len(df):,}",
        f"sample rates: {df['samplerate'].value_counts().to_dict()}",
        "",
        f"TARGET {n_target:,} files -> {tgt_path}",
        f"  species covered: {tgt['species'].nunique():,} (all recordings queued for {rounds_complete} species)",
        f"  rounds: 1–{int(tgt['round'].max())} (round r = r-th best recording of each species)",
        f"  can pair: {int(tgt['can_pair'].sum()):,}   tier 1 (Malaysia): {int((tgt['tier'] == 1).sum()):,}",
        f"  est. annotation time at {SECONDS_PER_FILE:.0f} s/file: {n_target * SECONDS_PER_FILE / 3600:.0f} h",
        f"RESERVE {n_reserve:,} files -> {res_path}",
        *([f"SHARDS: {args.shards} per list -> " + ", ".join(os.path.basename(s) for s in shard_paths)]
          if shard_paths else []),
        "",
        "Annotate with:",
        f"  python3 ~/Dropbox/Conda/MyBAD/annotation/StageA_pair_annotate_qt.py --list {tgt_path} --annotator <id>",
        "",
        "Note: Stage 4 deduplication has not been run on this pool yet; duplicates found later are dropped at extraction.",
        "Format locked at 16 kHz mono: labels mean 'bird audible at 16 kHz'.",
    ]
    with open(rep_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def build_nonbird_queue(args):
    """Queue every downloaded non-bird file, round-robin over (group, species)."""
    import mybad_common as mc
    # The Stage 3b table may hold duplicate rows while a download is running
    # (it is de-duplicated at the end of each run); keep the latest per id.
    df = pd.read_csv(args.downloads, low_memory=False).drop_duplicates("id", keep="last")
    df = df[df["group_dir"].isin([mc.group_dir(g) for g in config.NONBIRD_GROUPS])]
    df = df[df["path"].map(lambda p: isinstance(p, str) and os.path.exists(p))
            & (df["duration_s"] >= MIN_DURATION)]
    n_before = len(df)
    if "loudest3s_dbfs" in df.columns:
        # Near-silent at 16 kHz = ultrasonic-only (e.g. many insect recordings):
        # nothing a 16 kHz detector could learn from.
        lvl = pd.to_numeric(df["loudest3s_dbfs"], errors="coerce")
        df = df[lvl.isna() | (lvl >= config.NONBIRD_MIN_LOUDEST_DBFS)]
    n_silent = n_before - len(df)
    if df.empty:
        sys.exit("No downloaded non-bird files found (run Stage 1b and 3b first).")
    df = df.assign(
        species=df["path"].map(lambda p: os.path.basename(os.path.dirname(p))),
        my_first=(df["cnt"] != config.SPECIES_COUNTRY).astype(int),
        q_rank=df["q"].astype(str).str.strip().str.upper().map(QUALITY_ORDER).fillna(9).astype(int))
    df = df.sort_values(["group_dir", "species", "my_first", "q_rank", "id"])
    groups = {k: g["path"].tolist() for k, g in df.groupby(["group_dir", "species"])}
    order = mc.round_robin(groups)
    os.makedirs(args.out, exist_ok=True)
    out_txt = os.path.join(args.out, "nonbirds_all.txt")
    stamp, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    with open(out_txt, "w") as f:
        f.write(f"# MyBAD non-bird annotation queue, built {stamp}, code {commit}\n" + "\n".join(order) + "\n")
    rank = {p: i + 1 for i, p in enumerate(order)}
    df.assign(rank=df["path"].map(rank)).sort_values("rank").drop(
        columns=["my_first", "q_rank"]).to_csv(os.path.join(args.out, "nonbirds_queue.csv"), index=False)
    lines = [f"MyBAD non-bird annotation queue — {stamp}", f"code commit: {commit}",
             f"files: {len(order):,} -> {out_txt}",
             "per group: " + str(df["group_dir"].value_counts().to_dict()),
             f"Malaysian: {int((df['cnt'] == config.SPECIES_COUNTRY).sum()):,}",
             f"left out as near-silent at 16 kHz (loudest 3 s < {config.NONBIRD_MIN_LOUDEST_DBFS} dBFS): {n_silent}",
             f"est. annotation time at 10 s/file: {len(order) * 10 / 3600:.1f} h"]
    with open(os.path.join(args.out, "nonbirds_queue_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
