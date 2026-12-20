#!/usr/bin/env python3
"""
Stage1b_xc_fetch_nonbird_metadata.py

Fetch Xeno-Canto metadata for NON-BIRD recordings (negative-class top-up for
MyBAD, BUILD_PLAN.md Stage 1b): every group in config.NONBIRD_GROUPS
(grasshoppers, frogs, land mammals, bats) from every country in
config.NONBIRD_COUNTRIES (ASEAN).

Filters, applied before anything is written (nothing filtered out is recorded):
  * uploaded after config.MAX_UPLOAD_DATE  -> dropped (snapshot freeze)
  * ND licence (config.EXCLUDED_LICENSE_TOKEN) -> dropped
  * shorter than config.MIN_DURATION_SEC (XC 'length') -> dropped

Species identity does not matter for negatives, so 'Identity unknown' records
are kept. A recording is a negative only after an annotator confirms that no
bird is audible in the chosen window (Stage 5).

Output: config.STAGE1B_OUTPUT_CSV (one row per recording, with 'group' and
'group_dir' columns) and Stage1b_report.txt.

Usage:
  export XENO_API_KEY=...
  python Stage1b_xc_fetch_nonbird_metadata.py
  python Stage1b_xc_fetch_nonbird_metadata.py --groups frogs --countries Malaysia
"""

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

import config
import mybad_common as mc
from Stage1_xc_fetch_bird_metadata import (MAX_YEAR, fetch_all_pages, is_nd_licence,
                                           logger, parse_length_to_seconds,
                                           uploaded_by_cutoff)


def filter_records(df):
    """Apply the freeze, ND and minimum-length rules. Returns (kept, counts)."""
    counts = {"fetched": len(df)}
    if df.empty:
        return df, counts
    after_freeze = df[uploaded_by_cutoff(df)]
    counts["after_upload_freeze"] = len(after_freeze)
    not_nd = after_freeze[~after_freeze["lic"].map(is_nd_licence)]
    counts["removed_nd"] = len(after_freeze) - len(not_nd)
    long_enough = not_nd[not_nd["length"].map(parse_length_to_seconds) >= config.MIN_DURATION_SEC]
    counts["removed_short"] = len(not_nd) - len(long_enough)
    counts["kept"] = len(long_enough)
    return long_enough, counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=config.NONBIRD_GROUPS)
    ap.add_argument("--countries", nargs="+", default=config.NONBIRD_COUNTRIES)
    ap.add_argument("--output-csv", default=config.STAGE1B_OUTPUT_CSV)
    args = ap.parse_args(argv)

    api_key = os.environ.get("XENO_API_KEY", "")
    if not api_key:
        sys.exit("XENO_API_KEY is not set.")

    frames, report = [], []
    for group in args.groups:
        for country in args.countries:
            query = f'grp:"{group}" cnt:"{country}" year:"<{MAX_YEAR + 1}"'
            recs = pd.DataFrame(fetch_all_pages(api_key, query))
            kept, counts = filter_records(recs)
            report.append({"group": group, "country": country, **counts})
            logger.info(f"{group:>13} {country:<12} {counts}")
            if not kept.empty:
                kept = kept.copy()
                kept["group"] = group
                kept["group_dir"] = mc.group_dir(group)
                frames.append(kept)

    out = (pd.concat(frames, ignore_index=True).drop_duplicates(subset=["id"], keep="first")
           if frames else pd.DataFrame())
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    out.to_csv(args.output_csv, index=False)

    rep = pd.DataFrame(report)
    totals = rep.groupby("group")[["fetched", "removed_nd", "removed_short", "kept"]].sum()
    lines = [f"Stage 1b non-bird metadata — {datetime.now().isoformat(timespec='seconds')}",
             f"code commit: {mc.git_commit()}",
             f"freeze: uploads <= {config.MAX_UPLOAD_DATE}; ND removed; < {config.MIN_DURATION_SEC}s removed",
             f"output: {args.output_csv} ({len(out):,} recordings)", "",
             "Totals per group:", totals.to_string(), "",
             "Per group x country (kept > 0):",
             rep[rep["kept"] > 0].to_string(index=False)]
    report_path = os.path.join(os.path.dirname(args.output_csv), "Stage1b_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
