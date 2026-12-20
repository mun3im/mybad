#!/usr/bin/env python3
"""
Stage3b_download_originals.py

Download Xeno-Canto recordings and store them at MyBAD's LOCKED format:
16 kHz, mono, PCM_16 FLAC (BUILD_PLAN.md Stage 3; decided 2026-12-20).

MyBAD targets bird detection on resource-constrained recorders, which sample at
16 kHz. Labels are defined at that bandwidth ("a bird is audible at 16 kHz"),
so nothing above 8 kHz is kept. Each original is converted on arrival with the
SAME ffmpeg converter that produced the v0 bird files
(Stage3_download_and_convert.convert_to_flac), so birds and non-birds share one
processing chain, which removes a codec/resampler difference between classes.
The original is then deleted; its format, rate, channels, size and SHA-256 are
kept in the table for provenance.

Output layout:  config.AUDIO_DIR/<group_dir>/<Species>/xc<id>_<q>.flac

Rules:
  * Recordings whose decoded length is under config.MIN_DURATION_SEC are
    deleted and NOT recorded (XC 'length' is whole seconds).
  * loudest3s_dbfs: RMS level of the loudest 3-s window AT 16 kHz. Ultrasonic-
    only recordings (many 96-256 kHz insect WAVs) are near-silent at 16 kHz;
    Stage 4b leaves them out of the annotation queue.
  * Downloads expected to exceed --max-expected-mb are skipped: a recording
    contributes one 3-s clip, so very long or very high-rate files cost far
    more bandwidth than they are worth (config.NONBIRD_MAX_EXPECTED_MB).

IDEMPOTENT: safe to run again and again (e.g. daily until the 2026-12-31 freeze).
  * A record is done when its row is in the output CSV AND its FLAC exists with
    the recorded size; anything else is processed again.
  * An original already on disk (from an earlier run) is converted, not
    downloaded; an unrecorded 16 kHz FLAC is validated and recorded.
  * Interrupted downloads (*.part) are resumed with HTTP Range, within a run and
    across runs. The output CSV is rewritten with one row per recording, and a
    lock file stops two runs from overlapping.

Only groups in config.NONBIRD_GROUPS are fetched from Stage 1b metadata (bats
are excluded); --group-dir forces a group (e.g. birds).

Usage:
  python Stage3b_download_originals.py                       # non-birds, Stage 1b metadata
  python Stage3b_download_originals.py --max-expected-mb 30 --workers 6
  python Stage3b_download_originals.py --metadata <csv> --group-dir birds
  python Stage3b_download_originals.py --limit 20 --dry-run
"""

import argparse
import csv
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
import requests

import config
import mybad_common as mc
from Stage1_xc_fetch_bird_metadata import parse_length_to_seconds as s1_length_seconds
from Stage3_download_and_convert import convert_to_flac, get_extension_from_url, logger, safe_str

OUT_FIELDS = ["id", "group", "group_dir", "en", "gen", "sp", "rec", "cnt", "lat", "lon",
              "lic", "q", "length", "smp", "path", "bytes", "sha256", "samplerate", "channels",
              "duration_s", "loudest3s_dbfs", "orig_ext", "orig_samplerate", "orig_channels",
              "orig_bytes", "orig_sha256", "downloaded_at"]

# Fetch order (Xeno-Canto serves ~10 KB/s per connection, so what arrives first
# matters): scarce, varied groups first; Malaysian recordings first; then the
# smallest expected download.
GROUP_PRIORITY = {"frogs": 0, "land_mammals": 0, "grasshoppers": 1, "birds": 2}

# Expected download size, calibrated on the first non-bird files (2026-12-20):
# XC WAVs ~2.07 B per (second x Hz) (mostly mono 16-bit); MP3s ~27.5 kB per second.
WAV_BYTES_PER_S_HZ = 2.07
MP3_BYTES_PER_S = 27_500


# ── Paths ────────────────────────────────────────────────────────────────────
def destination(row, audio_dir, group_dir_override=None):
    """(flac_path, original_path, group_dir, original_ext) for an XC record."""
    gdir = group_dir_override or safe_str(row.get("group_dir")) or mc.group_dir(row.get("group", "unknown"))
    name = safe_str(row.get("file-name")) or safe_str(row.get("file"))
    ext = os.path.splitext(name)[1].lower() if "." in name else get_extension_from_url(safe_str(row.get("file")))
    ext = ext or ".mp3"
    q = safe_str(row.get("q")) or "no_score"
    # XC leaves 'en' blank for some unidentified recordings: same folder as "Identity unknown".
    en = safe_str(row.get("en")) or "Identity unknown"
    stem = os.path.join(audio_dir, gdir, mc.species_dir(en), f"xc{int(float(row['id']))}_{q}")
    return stem + ".flac", stem + ".orig" + ext, gdir, ext


def expected_bytes(row):
    try:
        secs = s1_length_seconds(row.get("length"))
        smp = float(row.get("smp") or 48000)
    except (TypeError, ValueError):
        return float("inf")
    name = (safe_str(row.get("file-name")) or "").lower()
    return secs * smp * WAV_BYTES_PER_S_HZ if name.endswith(".wav") else secs * MP3_BYTES_PER_S


def priority_key(job):
    row, _flac, _orig, gdir, _ext, need_download = job
    return (1 if need_download else 0,        # converting / recording needs no bandwidth: first
            GROUP_PRIORITY.get(gdir, 1),
            0 if safe_str(row.get("cnt")) == config.SPECIES_COUNTRY else 1,
            expected_bytes(row))


def adopt_old_partial(orig_path):
    """Resume a partial download left by the pre-lock layout ('<stem><ext>.part').

    Both partials start at byte 0 of the same file, so the larger one is a
    superset: keep it under the current name and drop the other.
    """
    stem, ext = orig_path.rsplit(".orig", 1)
    old, new = stem + ext + ".part", orig_path + ".part"
    if not os.path.exists(old):
        return
    if not os.path.exists(new) or os.path.getsize(old) > os.path.getsize(new):
        os.replace(old, new)
    else:
        os.remove(old)


def original_on_disk(flac_path):
    """A complete original for this recording left by an earlier run, if any.

    Matches both this version's '<stem>.orig<ext>' and the earlier verbatim
    '<stem><ext>' layout (non-FLAC, not partial).
    """
    stem = os.path.splitext(flac_path)[0]
    for p in glob.glob(stem + ".*"):
        if p.endswith((".part", ".txt", ".flac")):
            continue
        if p.lower().endswith(mc.AUDIO_EXTENSIONS):
            return p
    return None


# ── Download ─────────────────────────────────────────────────────────────────
def download_resumable(url, dest, max_attempts=25, timeout=(20, 90)):
    """Download `url` to `dest`, RESUMING from `dest`.part with HTTP Range.

    Xeno-Canto connections often stall mid-file (read timeouts). Restarting
    from byte 0 on every retry wastes the bandwidth already spent, so large
    files may never finish. Here a retry continues where it stopped (XC answers
    Range requests with 206). If attempts run out, the .part file is kept and
    the next run resumes it.

    Returns (ok, error, bytes, seconds).
    """
    part, t0, total = dest + ".part", time.time(), None
    headers = {"User-Agent": config.USER_AGENT}
    for attempt in range(max_attempts):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        h = dict(headers, Range=f"bytes={have}-") if have else headers
        try:
            time.sleep(config.RATE_LIMIT_DELAY)
            with requests.get(url, headers=h, stream=True, timeout=timeout) as r:
                if r.status_code == 416 and have:            # nothing left to fetch
                    total = have
                elif r.status_code in (200, 206):
                    if r.status_code == 206:
                        cr = r.headers.get("Content-Range", "")
                        tail = cr.rsplit("/", 1)[1] if "/" in cr else ""
                        total = int(tail) if tail.isdigit() else None
                        mode = "ab"
                    else:                                     # server ignored Range: start over
                        cl = r.headers.get("Content-Length")
                        total = int(cl) if cl and cl.isdigit() else None
                        mode = "wb"
                    with open(part, mode) as f:
                        for chunk in r.iter_content(chunk_size=config.CHUNK_SIZE):
                            if chunk:
                                f.write(chunk)
                elif 400 <= r.status_code < 500 and r.status_code != 429:
                    return False, f"HTTP {r.status_code}", 0, time.time() - t0
                else:                                         # 429 / 5xx: wait and retry
                    time.sleep(min(120, 5 * 2 ** min(attempt, 4)))
                    continue
            size = os.path.getsize(part) if os.path.exists(part) else 0
            if total is None or size >= total:
                if size < config.MIN_BYTES_ACCEPTED:
                    os.remove(part)
                    return False, "empty or tiny file", size, time.time() - t0
                os.replace(part, dest)
                return True, "", size, time.time() - t0
        except requests.exceptions.RequestException as exc:
            logger.info(f"resume later ({os.path.basename(dest)}, {have:,} B so far): {type(exc).__name__}")
            time.sleep(min(60, 2 ** min(attempt, 6)))
    return False, f"incomplete after {max_attempts} attempts (partial kept; next run resumes)", 0, time.time() - t0


# ── Per-record processing ────────────────────────────────────────────────────
def loudest3s_dbfs(path):
    y, sr = mc.read_mono(path)
    win = mc.pair_core.loudest_window(y, sr, len(y) / sr)
    return mc.pair_core.window_levels_dbfs(y, sr, *win)[0] if win else float("-inf")


def process_one(row, flac, orig, gdir, ext, need_download):
    """Download (if needed) → check length → convert to 16 kHz FLAC → record.

    Returns ('ok'|'short'|'failed', out_row|msg).
    """
    os.makedirs(os.path.dirname(flac), exist_ok=True)
    if need_download:
        adopt_old_partial(orig)
        ok, err, _n, _t = download_resumable(safe_str(row.get("file")), orig)
        if not ok:
            return "failed", err
    out = {k: safe_str(row.get(k)) for k in ("en", "gen", "sp", "rec", "cnt", "lat", "lon",
                                             "lic", "q", "length", "smp")}
    out.update(id=int(float(row["id"])), group=safe_str(row.get("group")) or gdir, group_dir=gdir)

    if os.path.exists(orig):
        odur, osr, och = mc.audio_info(orig)
        if odur is None or odur < config.MIN_DURATION_SEC:
            os.remove(orig)
            return ("short", None) if odur is not None else ("failed", "unreadable original")
        out.update(orig_ext=os.path.splitext(orig)[1].replace(".orig", "") or ext,
                   orig_samplerate=osr, orig_channels=och,
                   orig_bytes=os.path.getsize(orig), orig_sha256=mc.sha256_file(orig))
        ok, err = convert_to_flac(orig, flac + ".tmp.flac")
        if not ok:
            return "failed", err
        os.replace(flac + ".tmp.flac", flac)
        os.remove(orig)

    dur, sr, ch = mc.audio_info(flac)
    if dur is None:
        os.remove(flac)
        return "failed", "unreadable FLAC"
    if dur < config.MIN_DURATION_SEC:
        os.remove(flac)
        return "short", None
    out.update(path=flac, bytes=os.path.getsize(flac), sha256=mc.sha256_file(flac),
               samplerate=sr, channels=ch, duration_s=round(dur, 3),
               loudest3s_dbfs=mc.pair_core.fmt(loudest3s_dbfs(flac), 2),
               downloaded_at=datetime.now().isoformat(timespec="seconds"))
    return "ok", out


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


def plan_jobs(meta, done_rows, audio_dir, group_dir, limit=None, max_expected_mb=None):
    """Per record: done, record (FLAC present), convert (original present), fetch, or skip large."""
    jobs, counts = [], {"done": 0, "record": 0, "convert": 0, "fetch": 0, "skipped_large": 0}
    for _, row in meta.iterrows():
        xc_id = int(float(row["id"]))
        flac, orig, gdir, ext = destination(row, audio_dir, group_dir)
        rec = done_rows.get(xc_id)
        # Done = the row points at an existing 16 kHz FLAC of the recorded size.
        # Rows from the pre-lock version point at originals: those get converted.
        if rec is not None and str(rec.get("path")).endswith(".flac") and \
                os.path.exists(str(rec.get("path"))) and \
                os.path.getsize(rec["path"]) == int(float(rec.get("bytes") or -1)):
            counts["done"] += 1
            continue
        if os.path.exists(flac):
            jobs.append((row, flac, orig, gdir, ext, False))
            counts["record"] += 1
            continue
        existing = original_on_disk(flac)
        if existing:
            jobs.append((row, flac, existing, gdir, ext, False))
            counts["convert"] += 1
            continue
        has_partial = os.path.exists(orig + ".part") or os.path.exists(
            orig.replace(".orig", "", 1) + ".part")
        if (max_expected_mb and not has_partial
                and expected_bytes(row) > max_expected_mb * 1e6):
            counts["skipped_large"] += 1
            continue
        jobs.append((row, flac, orig, gdir, ext, True))
        counts["fetch"] += 1
    jobs.sort(key=priority_key)
    if limit:
        jobs = jobs[:limit]
    return jobs, counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default=config.STAGE1B_OUTPUT_CSV)
    ap.add_argument("--audio-dir", default=config.AUDIO_DIR)
    ap.add_argument("--group-dir", default=None, help="Force a group folder (e.g. 'birds')")
    ap.add_argument("--output-csv", default=config.STAGE3B_OUTPUT_CSV)
    ap.add_argument("--max-expected-mb", type=float, default=None,
                    help="Skip downloads expected to exceed this size (one 3-s clip per recording)")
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
                               args.limit, args.max_expected_mb)
        logger.info(f"{len(meta):,} records: {plan}")
        if args.dry_run:
            for row, flac, _o, _g, _e, dl in jobs[:20]:
                print(f"  {row['id']} -> {flac}" + ("" if dl else "  (no download)"))
            return

        counts = {"ok": 0, "short": 0, "failed": 0}
        # Rows from earlier versions of this table may lack newer columns.
        if not old.empty and list(pd.read_csv(args.output_csv, nrows=0).columns) != OUT_FIELDS:
            old.reindex(columns=OUT_FIELDS).to_csv(args.output_csv, index=False)
        new_file = not os.path.exists(args.output_csv) or os.path.getsize(args.output_csv) == 0
        t0 = time.time()
        with open(args.output_csv, "a", newline="") as fout, \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            w = csv.DictWriter(fout, fieldnames=OUT_FIELDS, extrasaction="ignore")
            if new_file:
                w.writeheader()
            futures = {pool.submit(process_one, *j): j for j in jobs}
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
        full = full[full["path"].map(lambda p: isinstance(p, str) and os.path.exists(p))]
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
