#!/usr/bin/env python3
"""
Stage3a_seed_from_existing_flacs.py

Pre-populate FLAC_OUTPUT_DIR with FLACs already converted by earlier pipelines on the
same drive, so Stage3 (which skips existing files) only downloads what is missing.

For each record in the Stage1 selection, look for xc{id}_*.flac in SEED_SOURCE_DIRS
(a PCM_16 copy is preferred; otherwise the first usable copy in listed order) and place
it at the exact path Stage3 would write:
  FLAC_OUTPUT_DIR/{sanitized en}/xc{id}_{q}.flac

  - Source already 16 kHz mono PCM_16  -> APFS clone (cp -c), no extra disk space
  - Source 16 kHz mono, other bit depth -> re-encoded to PCM_16 with ffmpeg
  - Anything else, or shorter than 3.01 s -> ignored (Stage3 will download it)

Usage:
  python Stage3a_seed_from_existing_flacs.py --dry-run
  python Stage3a_seed_from_existing_flacs.py
"""

import argparse
import os
import re
import subprocess
import sys
import logging
from collections import Counter

import pandas as pd
import soundfile as sf

try:
    import config
except ImportError:
    print("ERROR: config.py not found. Please ensure config.py is in the same directory.")
    sys.exit(1)

from Stage3_download_and_convert import sanitize_folder_name, safe_str

# Earlier converted FLAC trees on the same volume, most trusted first
SEED_SOURCE_DIRS = [
    "/Volumes/Evo/xc-asean-flac original",           # SEABAD-era, all PCM_16
    "/Volumes/Evo/SEABAD_dev/asean-flacs",           # SEABAD Stage3 output, mostly PCM_24
    "/Volumes/Evo/SEABADv2/asean-flacs",             # mixed PCM_16 / PCM_24
    "/Volumes/Evo/XC-All-Malaysian-Birds-16k-flac",  # pre-SEABAD, PCM_16
]
MIN_DURATION_SEC = 3.01  # same threshold as Stage3 post-conversion check

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("seed_flacs")


def index_sources() -> dict:
    """xc id -> list of source paths, in SEED_SOURCE_DIRS order."""
    index = {}
    for src in SEED_SOURCE_DIRS:
        if not os.path.isdir(src):
            logger.warning(f"Seed source missing, skipping: {src}")
            continue
        n = 0
        for root, _, files in os.walk(src):
            for f in files:
                m = re.match(r"xc(\d+)_.*\.flac$", f)
                if m:
                    index.setdefault(m.group(1), []).append(os.path.join(root, f))
                    n += 1
        logger.info(f"{src}: {n} flacs indexed")
    return index


def q_char_of(q: str) -> str:
    """Same rule as Stage3: unrated -> 'U', else first letter."""
    if not q or q.lower() in ("no score", "unrated", "unknown"):
        return "U"
    return q[0].upper()


def pick_source(candidates: list):
    """First usable PCM_16 candidate, else first usable candidate; (None, None) if none usable."""
    usable = []
    for path in candidates:
        try:
            info = sf.info(path)
        except Exception as e:
            logger.warning(f"Unreadable source {path}: {e}")
            continue
        if (info.samplerate == config.TARGET_SAMPLE_RATE and info.channels == config.TARGET_CHANNELS
                and info.duration >= MIN_DURATION_SEC):
            if info.subtype == config.TARGET_SUBTYPE:
                return path, info
            usable.append((path, info))
    return usable[0] if usable else (None, None)


def main():
    parser = argparse.ArgumentParser(description="Seed FLAC_OUTPUT_DIR from earlier FLAC trees")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be seeded")
    args = parser.parse_args()

    sel = pd.read_csv(config.STAGE3_INPUT_CSV, dtype=object)
    sel = sel[~sel["lic"].astype(str).str.lower().str.contains(config.EXCLUDED_LICENSE_TOKEN, regex=False)]
    index = index_sources()

    stats = Counter()
    for _, row in sel.iterrows():
        id_str = str(int(float(safe_str(row["id"]))))
        dest_dir = os.path.join(config.FLAC_OUTPUT_DIR, sanitize_folder_name(safe_str(row.get("en", ""))))
        dest = os.path.join(dest_dir, f"xc{id_str}_{q_char_of(safe_str(row.get('q', '')))}.flac")

        if os.path.exists(dest):
            stats["already_present"] += 1
            continue
        candidates = index.get(id_str)
        if not candidates:
            stats["not_found"] += 1
            continue

        src, info = pick_source(candidates)
        if src is None:
            stats["bad_source"] += 1
            continue

        same_format = info.subtype == config.TARGET_SUBTYPE
        stats["cloned" if same_format else "reencoded"] += 1
        if args.dry_run:
            continue

        os.makedirs(dest_dir, exist_ok=True)
        if same_format:
            subprocess.run(["cp", "-c", src, dest], check=True)
        else:
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                            "-i", src, "-sample_fmt", "s16", "-compression_level", "5", dest], check=True)

    logger.info(f"{'[DRY RUN] ' if args.dry_run else ''}Seed summary for {len(sel):,} selected records: "
                f"{dict(stats)}")


if __name__ == "__main__":
    main()
