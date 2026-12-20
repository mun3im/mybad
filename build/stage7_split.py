#!/usr/bin/env python3
"""
stage7_split.py — BUILD_PLAN.md Stage 7.

Deterministic train/val/test split GROUPED BY RECORDIST: every clip from one
recordist (all their devices, sites and recordings) lands in the same
partition, so recording equipment can't link training and test data
(reviewer concern R2-1). Pairs share a recording, so they never split.

partition = bucket(SHA-1(SPLIT_SALT + recordist)) mod 100:
            < SPLIT_TRAIN_PCT -> train, < +SPLIT_VAL_PCT -> val, else test.
No random seed is involved: the same recordist always maps to the same
partition, in every rebuild and as the dataset grows.

Recordings with no recordist name are grouped by their own xc id. Rows with
source == 'field_continuous' are always test (MyBAD-Field is test-only).

Output: metadata/Stage7out_split.csv  (+ Stage7_report.txt)
"""

import argparse
import hashlib
import os
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "positive-label-curation"))
import config                 # noqa: E402
import mybad_common as mc     # noqa: E402


def recordist_key(rec, xc_id):
    name = " ".join(str(rec).split()).lower() if isinstance(rec, str) else ""
    return name if name and name != "nan" else f"xc{int(xc_id)}"


def partition_for(key, salt=config.SPLIT_SALT,
                  train=config.SPLIT_TRAIN_PCT, val=config.SPLIT_VAL_PCT):
    bucket = int(hashlib.sha1((salt + key).encode("utf-8")).hexdigest(), 16) % 100
    return "train" if bucket < train else "val" if bucket < train + val else "test"


def split(df):
    df = df.copy()
    df["split_group"] = [recordist_key(r, x) for r, x in zip(df["rec"], df["xc_id"])]
    df["partition"] = df["split_group"].map(partition_for)
    if "source" in df.columns:
        df.loc[df["source"] == "field_continuous", "partition"] = "test"
    return df


def report(df):
    lines = [f"clips: {len(df):,}   recordist groups: {df['split_group'].nunique():,}"]
    tab = df.groupby(["partition", "label"]).size().unstack(fill_value=0)
    lines += ["clips by partition x label:", tab.to_string()]
    pos = df[df["label"] == mc.POS]
    train_sp = set(pos.loc[pos["partition"] == "train", "species"])
    for part in ("val", "test"):
        sp = set(pos.loc[pos["partition"] == part, "species"])
        lines.append(f"{part}: {len(sp)} species with positives, {len(sp - train_sp)} unseen in train")
    broken = df[df["paired"].astype(bool)].groupby("pair_id")["partition"].nunique()
    lines.append(f"pairs split across partitions (must be 0): {int((broken > 1).sum())}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-csv", default=os.path.join(config.METADATA_DIR, "Stage6out_clips.csv"))
    ap.add_argument("--out-csv", default=os.path.join(config.METADATA_DIR, "Stage7out_split.csv"))
    args = ap.parse_args(argv)
    df = split(pd.read_csv(args.in_csv, low_memory=False))
    df.to_csv(args.out_csv, index=False)
    lines = [f"Stage 7 split — {datetime.now().isoformat(timespec='seconds')}  code {mc.git_commit()}",
             f"salt {config.SPLIT_SALT!r}, {config.SPLIT_TRAIN_PCT}/{config.SPLIT_VAL_PCT}/"
             f"{100 - config.SPLIT_TRAIN_PCT - config.SPLIT_VAL_PCT} by recordist"] + report(df)
    with open(os.path.join(os.path.dirname(args.out_csv), "Stage7_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return df


if __name__ == "__main__":
    main()
