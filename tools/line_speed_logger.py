#!/usr/bin/env python3
"""
line_speed_logger.py — log download speed around the clock, to find the best
hours for long Xeno-Canto downloads.

Every --interval seconds it records three numbers:
  line_kbps  general internet speed: 5 MB from Cloudflare's speed-test endpoint
  xc_kbps    Xeno-Canto on ONE connection: a 256 kB Range request on a fixed recording
  job_kbps   actual throughput of the running Stage 3b job: growth of the audio
             folders since the previous sample (0 when no job is running)
Separating them shows whether a slow hour is the local line or Xeno-Canto.

  python line_speed_logger.py log      # runs until stopped (Ctrl+C / kill)
  python line_speed_logger.py report   # median per hour of day, best hours first

Load is light: about 5.3 MB per sample, ~760 MB/day at the default 10 minutes.
Samples start every --interval seconds regardless of how long a probe takes.
"""

import argparse
import csv
import glob
import os
import subprocess
import time
from datetime import datetime

import requests

DEFAULT_OUT = "/Volumes/Evo/MyBAD/metadata/line_speed.csv"
AUDIO_DIR = "/Volumes/Evo/MyBAD/audio"
LINE_URL = "https://speed.cloudflare.com/__down?bytes=5000000"
XC_URL = "https://xeno-canto.org/971634/download"          # 4.5 MB MP3 (Eastern Gray Gibbon)
XC_RANGE = "bytes=0-262143"          # 256 kB: ~25 s at XC's ~10 KB/s per connection
FIELDS = ["timestamp", "hour", "line_kbps", "xc_kbps", "job_kbps", "job_running", "error"]


def timed_get(url, headers=None, timeout=(15, 120)):
    """KB/s for one GET (body fully read), or None on failure."""
    t0 = time.time()
    r = requests.get(url, headers=headers or {}, stream=True, timeout=timeout)
    r.raise_for_status()
    n = sum(len(c) for c in r.iter_content(64 * 1024))
    return n / 1000 / max(time.time() - t0, 1e-6)


def audio_bytes():
    return sum(os.path.getsize(p) for p in glob.glob(os.path.join(AUDIO_DIR, "**", "*"), recursive=True)
               if os.path.isfile(p) and not p.endswith(".txt"))


def job_running():
    return subprocess.run(["pgrep", "-f", "Stage3b_download_originals"],
                          capture_output=True).returncode == 0


def log(out, interval):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    new = not os.path.exists(out)
    prev_bytes, prev_t = audio_bytes(), time.time()
    print(f"logging every {interval}s to {out} (Ctrl+C to stop)", flush=True)
    while True:
        t_start = time.time()
        row, errs = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                     "hour": datetime.now().hour}, []
        for key, url, hdr in (("line_kbps", LINE_URL, None),
                              ("xc_kbps", XC_URL, {"Range": XC_RANGE, "User-Agent": "mybad-speedlog/1.0"})):
            try:
                row[key] = round(timed_get(url, hdr), 1)
            except Exception as exc:                     # noqa: BLE001
                row[key] = ""
                errs.append(f"{key}:{type(exc).__name__}")
        b, t = audio_bytes(), time.time()
        row["job_kbps"] = round(max(0, b - prev_bytes) / 1000 / max(t - prev_t, 1e-6), 1)
        row["job_running"] = int(job_running())
        row["error"] = ";".join(errs)
        prev_bytes, prev_t = b, t
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
                new = False
            w.writerow(row)
        print(row, flush=True)
        time.sleep(max(0.0, interval - (time.time() - t_start)))


def report(out):
    import pandas as pd
    df = pd.read_csv(out)
    for c in ("line_kbps", "xc_kbps", "job_kbps"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    running = df[df["job_running"] == 1]
    by_hour = df.groupby("hour").agg(samples=("timestamp", "size"),
                                     line_kbps=("line_kbps", "median"),
                                     xc_kbps=("xc_kbps", "median"))
    by_hour["job_kbps"] = running.groupby("hour")["job_kbps"].median()
    span = f"{df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]} ({len(df)} samples)"
    print(f"Line speed log {span}\nmedian KB/s per hour of day (job_kbps only while a download job runs):\n")
    print(by_hour.round(0).to_string())
    best = by_hour.sort_values("xc_kbps", ascending=False).head(6).index.tolist()
    print(f"\nfastest Xeno-Canto hours: {best}")
    if by_hour["xc_kbps"].notna().sum() >= 2:
        print(f"Xeno-Canto best/worst hour ratio: {by_hour['xc_kbps'].max() / by_hour['xc_kbps'].min():.1f}x")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["log", "report"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--interval", type=int, default=600)
    args = ap.parse_args()
    if args.command == "log":
        log(args.out, args.interval)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
