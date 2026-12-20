#!/usr/bin/env python3
"""
stage10_manifest.py — BUILD_PLAN.md Stage 10: release package.

Builds  release/MyBAD_<version>/  from the selected clips:
  audio/16k/<partition>/<label>/<clip_id>.wav      model-input copies
  audio/native/<partition>/<label>/<clip_id>.wav   (only where native != 16 kHz)
  mybad_clips.csv     one row per clip (partition, label, source, species,
                      xc_id, recordist, country, licence, levels, audit status)
  SHA256SUMS          checksums of every audio file and the manifest
  DATASHEET.md        counts by partition/label/source/group (auto-filled)
  PROVENANCE.txt      code commit, build time, input tables with SHA-256

Files are APFS clones of the clips (no extra space); --copy-mode copy for
other filesystems.

Usage:
  python stage10_manifest.py --version 0.1-phase0
"""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "positive-label-curation"))
import config                 # noqa: E402
import mybad_common as mc     # noqa: E402

MANIFEST_COLS = ["clip_id", "partition", "label", "source", "group", "species", "gen", "sp", "en",
                 "xc_id", "q", "rec", "cnt", "lic", "pair_id", "onset_s", "src_sr",
                 "rms_dbfs", "peak_dbfs", "neg_tier", "annotator", "qa_status",
                 "file_16k", "file_native"]


def place(src, dst, mode):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    if mode == "clone":
        r = subprocess.run(["cp", "-c", src, dst], capture_output=True)
        if r.returncode == 0:
            return
    shutil.copy2(src, dst)


def build(balanced, audit, out_dir, copy_mode="clone"):
    sel = balanced[balanced["selected"].astype(bool)].copy()
    # Audit verdicts: b = bird audible, n = no bird, u = unsure. What counts as
    # a failure depends on the label.
    qa = {mc.NEG: {"b": "audit_fail", "n": "audit_ok", "u": "audit_unsure"},
          mc.POS: {"b": "audit_ok", "n": "audit_fail", "u": "audit_unsure"}}
    verdict = dict(zip(audit["clip_id"], audit["verdict"])) if audit is not None else {}
    sel["qa_status"] = [qa[lab].get(verdict.get(c, ""), "unaudited")
                        for c, lab in zip(sel["clip_id"], sel["label"])]
    files16, filesnat = [], []
    for row in sel.itertuples():
        rel16 = os.path.join("audio", "16k", row.partition, row.label, row.clip_id + ".wav")
        place(row.path_16k, os.path.join(out_dir, rel16), copy_mode)
        files16.append(rel16)
        if row.path_native != row.path_16k:
            relnat = os.path.join("audio", "native", row.partition, row.label, row.clip_id + ".wav")
            place(row.path_native, os.path.join(out_dir, relnat), copy_mode)
            filesnat.append(relnat)
        else:
            filesnat.append(rel16)
    sel["file_16k"], sel["file_native"] = files16, filesnat
    manifest = sel.reindex(columns=MANIFEST_COLS).sort_values(["partition", "label", "clip_id"])
    manifest.to_csv(os.path.join(out_dir, "mybad_clips.csv"), index=False)
    return manifest


def write_checksums(out_dir):
    paths = []
    for root, _d, files in os.walk(out_dir):
        for f in files:
            if f.endswith(".wav") or f == "mybad_clips.csv":
                paths.append(os.path.relpath(os.path.join(root, f), out_dir))
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fo:
        for rel in sorted(paths):
            fo.write(f"{mc.sha256_file(os.path.join(out_dir, rel))}  {rel}\n")
    return len(paths)


def write_datasheet(manifest, out_dir, version):
    t = manifest.groupby(["partition", "label"]).size().unstack(fill_value=0)
    s = manifest[manifest["label"] == mc.NEG].groupby(["partition", "source"]).size().unstack(fill_value=0)
    g = manifest.groupby(["group", "label"]).size().unstack(fill_value=0)
    pos = manifest[manifest["label"] == mc.POS]
    text = f"""# MyBAD {version} — datasheet (auto-generated {datetime.now().date()})

MyBAD (Malaysian Bird Audio Detection): 3-second clips for binary bird-presence
detection, successor to SEABAD. Bird-free clips come from the same recordings
as bird-present clips (pairs), from non-bird Xeno-Canto recordings, and (in
later versions) from Malaysian field recordings. No CC-*-ND material. Split
grouped by recordist; 1:1 positives:negatives in every partition.

## Clips by partition and label
{mc.df_to_markdown(t)}

## Negatives by source
{mc.df_to_markdown(s)}

## Clips by group
{mc.df_to_markdown(g)}

## Coverage
- species with positives: {pos['species'].nunique():,}
- recordings contributing pairs: {manifest['pair_id'].replace('', pd.NA).dropna().nunique():,}
- QA status: {manifest['qa_status'].value_counts().to_dict()}

## Known limitations of this version
- Phase 0 audio is the 16 kHz v0 conversion: content above 8 kHz was not available
  to annotators or to the clips.
- See BUILD_PLAN.md in the code repository for open items.
"""
    with open(os.path.join(out_dir, "DATASHEET.md"), "w") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="0.1-phase0")
    ap.add_argument("--balanced-csv", default=os.path.join(config.METADATA_DIR, "Stage8out_balanced.csv"))
    ap.add_argument("--audit-csv", default=os.path.join(config.METADATA_DIR, "Stage9_audit.csv"))
    ap.add_argument("--release-dir", default=config.RELEASE_DIR)
    ap.add_argument("--copy-mode", choices=["clone", "copy"], default="clone")
    args = ap.parse_args(argv)

    out_dir = os.path.join(args.release_dir, f"MyBAD_{args.version}")
    if os.path.exists(os.path.join(out_dir, "mybad_clips.csv")):
        sys.exit(f"{out_dir} already holds a release; choose a new --version.")
    os.makedirs(out_dir, exist_ok=True)
    balanced = pd.read_csv(args.balanced_csv, low_memory=False)
    audit = (pd.read_csv(args.audit_csv, dtype=str).fillna("")
             if os.path.exists(args.audit_csv) else None)
    manifest = build(balanced, audit, out_dir, args.copy_mode)
    n_files = write_checksums(out_dir)
    write_datasheet(manifest, out_dir, args.version)
    inputs = [p for p in (args.balanced_csv, args.audit_csv) if os.path.exists(p)]
    with open(os.path.join(out_dir, "PROVENANCE.txt"), "w") as f:
        f.write(f"MyBAD {args.version}\nbuilt: {datetime.now().isoformat(timespec='seconds')}\n"
                f"code commit: {mc.git_commit()}  (https://github.com/mun3im/mybad)\n")
        for p in inputs:
            f.write(f"input: {p}  sha256 {mc.sha256_file(p)}\n")
    print(f"MyBAD {args.version}: {len(manifest):,} clips, {n_files:,} checksummed files -> {out_dir}")
    return manifest


if __name__ == "__main__":
    main()
