#!/usr/bin/env python3
"""
mybad_common.py — helpers shared by the MyBAD build stages (1b, 3b, 4b, 6–10).

The annotation sidecar format and log are defined once, in
../annotation/pair_core.py, and imported from there.
"""

import hashlib
import math
import os
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "annotation"))
import pair_core  # noqa: E402  (sidecar + log format, single source of truth)

POS, NEG = pair_core.POS, pair_core.NEG
AUDIO_EXTENSIONS = (".flac", ".wav", ".mp3", ".ogg", ".m4a", ".mpeg", ".aac")
XC_FILE_RE = re.compile(r"^xc(\d+)_([A-Za-z-]*)\.(\w+)$")


# ── Naming ───────────────────────────────────────────────────────────────────
def group_dir(group):
    """'land mammals' -> 'land_mammals'; directory name for an XC group."""
    return re.sub(r"[^a-z0-9]+", "_", str(group).strip().lower()).strip("_")


def species_dir(en):
    """Folder name for an English species name.

    Identical to Stage3_download_and_convert.sanitize_folder_name, so files
    fetched by any stage land in the same species folders as the v0 clones.
    """
    if not isinstance(en, str) or en.strip() == "":
        return "unknown_species"
    s = en.strip()
    for ch in ('/', '\\', ':', '*', '?', '"', '<', '>', '|'):
        s = s.replace(ch, "_")
    return "_".join(s.split())


def parse_xc_filename(path):
    """(xc_id:int, quality:str) from 'xc123456_A.flac', else (None, '')."""
    m = XC_FILE_RE.match(os.path.basename(path))
    return (int(m.group(1)), m.group(2)) if m else (None, "")


def group_of_path(path, audio_dir):
    """First directory component of `path` below `audio_dir` (e.g. 'birds')."""
    rel = os.path.relpath(path, audio_dir)
    return rel.split(os.sep)[0] if not rel.startswith("..") else ""


# ── Provenance ───────────────────────────────────────────────────────────────
def git_commit():
    """Short commit of this repo, '+dirty' if the tree has local changes."""
    try:
        rev = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        return (rev or "unknown") + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ── Audio ────────────────────────────────────────────────────────────────────
def audio_info(path):
    """(duration_s, samplerate, channels) via soundfile, ffprobe as fallback."""
    try:
        info = sf.info(path)
        return info.frames / info.samplerate, info.samplerate, info.channels
    except Exception:                                    # noqa: BLE001
        pass
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels:format=duration",
             "-of", "default=noprint_wrappers=1", path],
            capture_output=True, text=True, timeout=20).stdout
        vals = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        return float(vals["duration"]), int(vals["sample_rate"]), int(vals["channels"])
    except Exception:                                    # noqa: BLE001
        return None, None, None


def read_mono(path):
    """(float32 mono samples in [-1, 1], samplerate). Falls back to librosa."""
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        return y.mean(axis=1), sr
    except Exception:                                    # noqa: BLE001
        import librosa
        y, sr = librosa.load(path, sr=None, mono=True)
        return y.astype(np.float32), sr


def resample(y, sr_in, sr_out):
    if sr_in == sr_out:
        return y
    import librosa
    return librosa.resample(y, orig_sr=sr_in, target_sr=sr_out, res_type="soxr_hq").astype(np.float32)


def write_pcm16(path, y, sr):
    """Write mono PCM_16 (WAV or FLAC by extension), clipping to full scale."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")


# ── Statistics ───────────────────────────────────────────────────────────────
def wilson_ci(k, n, z=1.96):
    """Wilson score interval for k successes in n trials: (p, lo, hi)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def round_robin(groups, key_order=None):
    """Interleave lists: one item from each group per round.

    `groups` is {key: [items...]}; keys are visited in `key_order` (default:
    sorted) every round. Used for species-balanced selection.
    """
    keys = list(key_order) if key_order is not None else sorted(groups)
    out, depth = [], 0
    while True:
        added = False
        for k in keys:
            items = groups.get(k, [])
            if depth < len(items):
                out.append(items[depth])
                added = True
        if not added:
            return out
        depth += 1


def df_to_markdown(df):
    """Markdown table for a small DataFrame (index included), no extra packages."""
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)
