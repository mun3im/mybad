#!/usr/bin/env python3
"""
stage8_balance.py — BUILD_PLAN.md Stage 8 (decision B3: 1:1 per partition).

Within each partition, selects equal numbers of positives and negatives:

  1. Every PAIR is kept whole (positive + its same-recording negative). Pairs
     are already 1:1, and keeping them intact preserves the paired metric and
     the pair-level split.
  2. Unpaired negatives (non-bird windows, field negatives) are matched by
     unpaired positives (bird files that gave no negative):
       - if there are more unpaired positives, the needed number is chosen
         SPECIES-BALANCED: round-robin over species, species with the fewest
         selected positives in the partition first;
       - if there are more unpaired negatives, they are downsampled the same
         way, round-robin over (source, group, species).
  Within a species, the order is a deterministic seeded shuffle (BALANCE_SEED).

Clips listed in --exclude-clips (e.g. audit failures from Stage 9) are removed
first; a removed member of a pair takes its partner with it, so pairs stay whole.

Output: metadata/Stage8out_balanced.csv with a boolean `selected` column
(+ Stage8_report.txt).
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "positive-label-curation"))
import config                 # noqa: E402
import mybad_common as mc     # noqa: E402


def _shuffled(ids, seed):
    rng = np.random.default_rng(seed)
    ids = list(ids)
    rng.shuffle(ids)
    return ids


def _balanced_pick(sub, n, key_cols, already, seed):
    """Pick n clip_ids from `sub`, round-robin over key_cols groups.

    Groups with the fewest already-selected clips (by species, from `already`)
    come first in every round.
    """
    if n <= 0 or sub.empty:
        return []
    groups = {}
    for k, g in sub.groupby(key_cols):
        groups[k] = _shuffled(sorted(g["clip_id"]), seed)
    sp_of = dict(zip(sub["clip_id"], sub["species"]))
    def fewest_first(k):
        first_clip = groups[k][0]
        return (already.get(sp_of[first_clip], 0), str(k))
    order = sorted(groups, key=fewest_first)
    return mc.round_robin(groups, order)[:n]


def balance(df, exclude=(), seed=config.BALANCE_SEED):
    df = df.copy()
    df["paired"] = df["paired"].astype(bool)
    drop = set(exclude)
    # A pair loses both members if either is excluded.
    bad_pairs = set(df.loc[df["clip_id"].isin(drop) & df["paired"], "pair_id"])
    df["excluded"] = df["clip_id"].isin(drop) | (df["paired"] & df["pair_id"].isin(bad_pairs))
    df["selected"] = False

    for part, p in df[~df["excluded"]].groupby("partition"):
        pairs = p[p["paired"]]
        df.loc[pairs.index, "selected"] = True
        already = pairs[pairs["label"] == mc.POS]["species"].value_counts().to_dict()
        upos = p[~p["paired"] & (p["label"] == mc.POS)]
        uneg = p[~p["paired"] & (p["label"] == mc.NEG)]
        if len(upos) >= len(uneg):
            chosen_pos = _balanced_pick(upos, len(uneg), ["species"], already, seed)
            chosen = chosen_pos + list(uneg["clip_id"])
        else:
            chosen_neg = _balanced_pick(uneg, len(upos), ["source", "group", "species"], {}, seed)
            chosen = list(upos["clip_id"]) + chosen_neg
        df.loc[df["clip_id"].isin(chosen), "selected"] = True
    return df


def report(df):
    sel = df[df["selected"]]
    lines = [f"candidates: {len(df):,}   excluded: {int(df['excluded'].sum()):,}   selected: {len(sel):,}",
             "selected by partition x label:",
             sel.groupby(["partition", "label"]).size().unstack(fill_value=0).to_string(),
             "selected negatives by source:",
             sel[sel["label"] == mc.NEG].groupby(["partition", "source"]).size().unstack(fill_value=0).to_string(),
             f"species with selected positives: {sel.loc[sel['label'] == mc.POS, 'species'].nunique():,}"]
    imbalance = sel.groupby(["partition", "label"]).size().unstack(fill_value=0)
    if {mc.POS, mc.NEG} <= set(imbalance.columns):
        lines.append("1:1 check (pos - neg per partition, must be 0): "
                     + str((imbalance[mc.POS] - imbalance[mc.NEG]).to_dict()))
    return lines


def read_clip_list(path):
    if not path:
        return set()
    if path.endswith(".csv"):
        return set(pd.read_csv(path)["clip_id"])
    with open(path) as f:
        return {x.strip() for x in f if x.strip() and not x.startswith("#")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-csv", default=os.path.join(config.METADATA_DIR, "Stage7out_split.csv"))
    ap.add_argument("--out-csv", default=os.path.join(config.METADATA_DIR, "Stage8out_balanced.csv"))
    ap.add_argument("--exclude-clips", default=None,
                    help="clip_ids to drop (Stage 9 writes Stage9_audit_exclusions.txt)")
    args = ap.parse_args(argv)
    df = balance(pd.read_csv(args.in_csv, low_memory=False), read_clip_list(args.exclude_clips))
    df.to_csv(args.out_csv, index=False)
    lines = [f"Stage 8 balance — {datetime.now().isoformat(timespec='seconds')}  code {mc.git_commit()}",
             f"exclusions: {args.exclude_clips or 'none'}"] + report(df)
    with open(os.path.join(os.path.dirname(args.out_csv), "Stage8_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return df


if __name__ == "__main__":
    main()
