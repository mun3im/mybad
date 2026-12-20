#!/usr/bin/env python3
"""
Stage3b_download_originals.py

Download Xeno-Canto ORIGINAL files verbatim (no resampling, no re-encoding)
into  config.AUDIO_DIR/<group_dir>/<Species>/xc<id>_<q><ext>  (BUILD_PLAN.md
Stage 3). Used now for non-birds (Stage 1b metadata) and later for native-rate
birds (growth step after decision B1).

For every file: SHA-256, bytes, format, sample rate, channels and DECODED
duration are recorded. XC 'length' is whole seconds, so a file whose decoded
duration is under config.MIN_DURATION_SEC is deleted and NOT written to the
output CSV: no recording under 3 s survives into any output (only a count is
reported).

IDEMPOTENT: safe to run again and again (e.g. daily until the 2026-12-31 freeze).
  * A record is done when its row is in the output CSV AND its file exists
    with the recorded size; anything else is fetched again.
  * Files already on disk at native rate but missing from the CSV are adopted
    (validated and recorded) without downloading.
  * Interrupted downloads (*.part) are discarded and restarted.
  * The output CSV is rewritten at the end with one row per recording.
  * A lock file stops two runs from overlapping.

--replace-nonnative: if a recording exists only as a converted copy whose
sample rate differs from the original's (XC 'smp'), e.g. the 16 kHz v0 FLAC
clones in audio/birds/, the original is downloaded and the converted copy is
deleted. Annotation sidecars (<stem>.txt) are kept: their window times are in
seconds and the stem is unchanged, so annotations carry over.

Only groups in config.NONBIRD_GROUPS are fetched from Stage 1b metadata
(bats are excluded); --group-dir forces a group (e.g. birds).

Usage:
  python Stage3b_download_originals.py --metadata <Stage1b csv>              # non-birds
  python Stage3b_download_originals.py --metadata <Stage1 csv> --group-dir birds
  python Stage3b_download_originals.py --metadata ... --limit 20 --dry-run
  python Stage3b_download_originals.py --metadata <bird csv> --group-dir birds --replace-nonnative
"""

import argparse
import csv
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

import config
import mybad_common as mc
from Stage3_download_and_convert import (download_url_to_path, get_extension_from_url,
                                         logger, safe_str)
from Stage1_xc_fetch_bird_metadata import parse_length_to_seconds as s1_length_seconds

OUT_FIELDS = ["id", "group", "group_dir", "en", "gen", "sp", "rec", "cnt", "lat", "lon",
              "lic", "q", "length", "smp", "path", "ext", "bytes", "sha256",
              "samplerate", "channels", "duration_s", "downloaded_at", "replaced"]


def existing_copies(dest):
    """Audio files for the same recording (same 'xc<id>_' prefix) in dest's folder."""
    folder = os.path.dirname(dest)
    prefix = os.path.basename(dest).split("_")[0] + "_"
    return [p for p in glob.glob(os.path.join(folder, prefix + "*"))
            if p.lower().endswith(mc.AUDIO_EXTENSIONS)]


def is_native(path, row):
    """True if `path` has the original sample rate (XC 'smp'); unknown smp -> True."""
    try:
        smp = int(float(row.get("smp")))
    except (TypeError, ValueError):
        return True
    _dur, sr, _ch = mc.audio_info(path)
    return sr == smp


class RunLock:
    """Refuse to run twice at once; a lock left by a dead process is taken over."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    pid = int(f.read().strip() or 0)
                os.kill(pid, 0)
                raise SystemExit(f"Another Stage 3b run is active (pid {pid}); lock {self.path}")
            except (ValueError, ProcessLookupError, PermissionError):
                pass                                    # stale lock
        with open(self.path, "w") as f:
            f.write(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        try:
            os.remove(self.path)
        except OSError:
            pass


def destination(row, audio_dir, group_dir_override=None):
    """Path an XC record is stored at, extension taken from its file name/URL."""
    gdir = group_dir_override or safe_str(row.get("group_dir")) or mc.group_dir(row.get("group", "unknown"))
    name = safe_str(row.get("file-name")) or safe_str(row.get("file"))
    ext = os.path.splitext(name)[1].lower() if "." in name else get_extension_from_url(safe_str(row.get("file")))
    ext = ext or ".mp3"
    q = safe_str(row.get("q")) or "no_score"
    # XC leaves 'en' blank for some unidentified recordings: same folder as "Identity unknown".
    en = safe_str(row.get("en")) or "Identity unknown"
    return os.path.join(audio_dir, gdir, mc.species_dir(en),
                        f"xc{int(float(row['id']))}_{q}{ext}"), gdir, ext


def fetch_one(row, dest, gdir, ext, force=False, replace=()):
    """Download (unless present and not forced), validate, then delete `replace`.

    Returns ('ok'|'short'|'failed', out_row|msg).
    """
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if force or not os.path.exists(dest):
        ok, err, _n, _t = download_url_to_path(safe_str(row.get("file")), dest)
        if not ok:
            return "failed", err
    dur, sr, ch = mc.audio_info(dest)
    if dur is None:
        os.remove(dest)
        return "failed", "unreadable audio"
    if dur < config.MIN_DURATION_SEC:
        os.remove(dest)
        return "short", None
    out = {k: safe_str(row.get(k)) for k in ("en", "gen", "sp", "rec", "cnt", "lat", "lon",
                                             "lic", "q", "length", "smp")}
    out.update(id=int(float(row["id"])), group=safe_str(row.get("group")) or gdir, group_dir=gdir,
               path=dest, ext=ext, bytes=os.path.getsize(dest), sha256=mc.sha256_file(dest),
               samplerate=sr, channels=ch, duration_s=round(dur, 3),
               downloaded_at=datetime.now().isoformat(timespec="seconds"))
    # Only after the original is safely in place: remove converted copies.
    removed = []
    for old in replace:
        if os.path.abspath(old) != os.path.abspath(dest) and os.path.exists(old):
            os.remove(old)
            removed.append(os.path.basename(old))
    out["replaced"] = ";".join(removed)
    return "ok", out


def plan_jobs(meta, done_rows, audio_dir, group_dir, replace_nonnative, limit=None):
    """Decide per record: skip, adopt (on disk, unrecorded), fetch, or replace."""
    jobs, counts = [], {"done": 0, "adopt": 0, "fetch": 0, "replace": 0}
    for _, row in meta.iterrows():
        xc_id = int(float(row["id"]))
        dest, gdir, ext = destination(row, audio_dir, group_dir)
        rec = done_rows.get(xc_id)
        if rec is not None and os.path.exists(rec["path"]) and \
                os.path.getsize(rec["path"]) == int(float(rec.get("bytes") or -1)):
            counts["done"] += 1
            continue
        copies = [c for c in existing_copies(dest) if not c.endswith(".part")]
        if os.path.exists(dest) and is_native(dest, row):
            others = tuple(c for c in copies if c != dest) if replace_nonnative else ()
            jobs.append((row, dest, gdir, ext, False, others))
            counts["adopt"] += 1
        elif copies and not replace_nonnative:
            counts["done"] += 1                         # converted copy kept as-is
            continue
        elif copies:
            stale = [c for c in copies if c != dest or not is_native(c, row)]
            jobs.append((row, dest, gdir, ext, True, tuple(stale)))
            counts["replace"] += 1
        else:
            jobs.append((row, dest, gdir, ext, False, ()))
            counts["fetch"] += 1
    jobs.sort(key=priority_key)
    if limit:
        jobs = jobs[:limit]
    return jobs, counts


# Fetch order (downloads are slow, ~50 KB/s, so what arrives first matters):
# scarce, varied groups first; Malaysian recordings first; then the smallest
# expected file (length x original sample rate), so huge ultrasonic WAVs come last.
GROUP_PRIORITY = {"frogs": 0, "land_mammals": 0, "grasshoppers": 1, "birds": 2}


def priority_key(job):
    row, _dest, gdir, *_ = job
    try:
        secs = s1_length_seconds(row.get("length"))
        size = secs * float(row.get("smp") or 48000)
    except (TypeError, ValueError):
        size = float("inf")
    return (GROUP_PRIORITY.get(gdir, 1),
            0 if safe_str(row.get("cnt")) == config.SPECIES_COUNTRY else 1,
            size)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default=config.STAGE1B_OUTPUT_CSV)
    ap.add_argument("--audio-dir", default=config.AUDIO_DIR)
    ap.add_argument("--group-dir", default=None, help="Force a group folder (e.g. 'birds')")
    ap.add_argument("--output-csv", default=config.STAGE3B_OUTPUT_CSV)
    ap.add_argument("--replace-nonnative", action="store_true",
                    help="Replace converted copies (e.g. 16 kHz v0 clones) with native originals")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    meta = pd.read_csv(args.metadata, low_memory=False)
    if "group" in meta.columns and not args.group_dir:
        meta = meta[meta["group"].isin(config.NONBIRD_GROUPS)]
    if args.group_dir == "birds" and "en" in meta.columns:
        # Unidentified BIRD recordings can't be labelled by species; for
        # non-birds (negatives) the species doesn't matter, so they stay.
        meta = meta[~meta["en"].isin(config.EXCLUDE_SPECIES)]

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    with RunLock(args.output_csv + ".lock"):
        old = (pd.read_csv(args.output_csv, low_memory=False)
               if os.path.exists(args.output_csv) and os.path.getsize(args.output_csv) else
               pd.DataFrame(columns=OUT_FIELDS))
        old = old.drop_duplicates("id", keep="last")
        done_rows = {int(r["id"]): r for r in old.to_dict("records")}
        jobs, plan = plan_jobs(meta, done_rows, args.audio_dir, args.group_dir,
                               args.replace_nonnative, args.limit)
        logger.info(f"{len(meta):,} records: {plan}")
        if args.dry_run:
            for row, dest, _g, _e, force, repl in jobs[:20]:
                print(f"  {row['id']} -> {dest}" + (f"  (replaces {[os.path.basename(r) for r in repl]})" if repl else ""))
            return

        # Interrupted downloads restart from scratch.
        for row, dest, *_ in jobs:
            part = dest + ".part"
            if os.path.exists(part):
                os.remove(part)

        counts = {"ok": 0, "short": 0, "failed": 0}
        new_file = not os.path.exists(args.output_csv) or os.path.getsize(args.output_csv) == 0
        t0 = time.time()
        with open(args.output_csv, "a", newline="") as fout, \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            w = csv.DictWriter(fout, fieldnames=OUT_FIELDS, extrasaction="ignore")
            if new_file:
                w.writeheader()
            futures = {pool.submit(fetch_one, *j): j for j in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                status, payload = fut.result()
                counts[status] += 1
                if status == "ok":
                    w.writerow(payload)
                    fout.flush()
                elif status == "failed":
                    logger.warning(f"xc{futures[fut][0]['id']}: {payload}")
                if i % 100 == 0:
                    logger.info(f"  {i:,}/{len(jobs):,}  {counts}  {time.time() - t0:.0f}s")

        # One row per recording (latest wins), only for files that still exist.
        full = pd.read_csv(args.output_csv, low_memory=False).drop_duplicates("id", keep="last")
        full = full[full["path"].map(os.path.exists)]
        tmp = args.output_csv + ".tmp"
        full.reindex(columns=OUT_FIELDS).to_csv(tmp, index=False)
        os.replace(tmp, args.output_csv)

    summary = (f"Stage 3b {datetime.now().isoformat(timespec='seconds')} code {mc.git_commit()}: "
               f"plan {plan}; {counts['ok']:,} ok, {counts['short']:,} under {config.MIN_DURATION_SEC}s "
               f"deleted (not recorded), {counts['failed']:,} failed (rerun to retry); "
               f"table now {len(full):,} recordings")
    with open(os.path.join(os.path.dirname(args.output_csv), "Stage3b_report.txt"), "a") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
