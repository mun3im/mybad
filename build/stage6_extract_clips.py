#!/usr/bin/env python3
"""
stage6_extract_clips.py — BUILD_PLAN.md Stage 6.

Cut the annotated 3-s windows out of the source recordings. The annotation
sidecars (<audio>.txt, `start<TAB>end<TAB>pos|neg`) are the source of truth
for WHERE the windows are; the annotation log adds WHO and the levels.

For each window, two mono PCM_16 WAVs:
  clips/16k/<label>/<group>/<clip_id>.wav     16 kHz, the model-input copy
  clips/native/<label>/<group>/<clip_id>.wav  source rate (only if != 16 kHz;
                                               otherwise path_native = path_16k)
No loudness normalisation (as in SEABAD): levels are part of the signal, and
training applies random gain instead.

clip_id = <group>_xc<id>_<onset ms, 7 digits>_<pos|neg>

Sources (column `source`):
  xc_bird               positive window from a bird recording
  xc_same_recording     negative window from the SAME bird recording (a pair)
  xc_nonbird            negative window from a non-bird recording

Output: metadata/Stage6out_clips.csv  (+ Stage6_report.txt)
"""

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "positive-label-curation"))
import config                 # noqa: E402
import mybad_common as mc     # noqa: E402

SEG = 3.0


def find_sidecars(audio_dir):
    """[(audio_path, sidecar_path)] for every annotated (non-empty) file."""
    out = []
    for root, _dirs, files in os.walk(audio_dir):
        stems = {os.path.splitext(f)[0]: f for f in files if f.lower().endswith(mc.AUDIO_EXTENSIONS)}
        for f in files:
            if f.endswith(".txt") and ".txt." not in f:
                stem = f[:-4]
                txt = os.path.join(root, f)
                if stem in stems and os.path.getsize(txt) > 0:
                    out.append((os.path.join(root, stems[stem]), txt))
    return sorted(out)


def load_metadata(paths):
    """{xc_id: row dict} from one or more metadata CSVs (Stage 1 / 1b / 3b)."""
    meta = {}
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        df = pd.read_csv(p, low_memory=False)
        df["id"] = pd.to_numeric(df["id"], errors="coerce")
        for row in df.dropna(subset=["id"]).to_dict("records"):
            meta.setdefault(int(row["id"]), row)
    return meta


def read_exclusions(path):
    """xc ids to drop (one per line or a CSV with an 'id'/'xc_id' column)."""
    if not path:
        return set()
    if path.endswith(".csv"):
        df = pd.read_csv(path)
        col = "xc_id" if "xc_id" in df.columns else "id"
        return set(pd.to_numeric(df[col], errors="coerce").dropna().astype(int))
    with open(path) as f:
        return {int(x.strip().lstrip("xc")) for x in f if x.strip() and not x.startswith("#")}


def extract(audio_dir, clips_dir, log_path, metadata_paths, exclude=None, force=False):
    # Keyed by path WITHOUT extension: a 16 kHz '.flac' annotated earlier may
    # since have been replaced by its native original (Stage 3b), same stem.
    latest = {os.path.splitext(k)[0]: v for k, v in
              (mc.pair_core.load_latest_log(log_path) if log_path else {}).items()}
    meta = load_metadata(metadata_paths)
    exclude = exclude or set()
    rows, skipped = [], {"excluded": 0, "unreadable": 0, "short_window": 0}

    for audio_path, txt in find_sidecars(audio_dir):
        xc_id, q = mc.parse_xc_filename(audio_path)
        if xc_id is None:
            continue
        if xc_id in exclude:
            skipped["excluded"] += 1
            continue
        group = mc.group_of_path(audio_path, audio_dir)
        windows = mc.pair_core.read_pair_sidecar(txt)
        labels = {lab for _s, _e, lab in windows}
        paired = group == "birds" and labels == {mc.POS, mc.NEG}
        try:
            y, sr = mc.read_mono(audio_path)
        except Exception:                                # noqa: BLE001
            skipped["unreadable"] += 1
            continue
        log = latest.get(os.path.splitext(audio_path)[0], {})
        m = meta.get(xc_id, {})
        for start, _end, lab in windows:
            a = int(round(start * sr))
            clip = y[a:a + int(round(SEG * sr))]
            if len(clip) < int(round(SEG * sr)) - 1:
                skipped["short_window"] += 1
                continue
            onset_ms = int(round(start * 1000))
            clip_id = f"{group}_xc{xc_id}_{onset_ms:07d}_{lab}"
            p16 = os.path.join(clips_dir, "16k", lab, group, clip_id + ".wav")
            pnat = (p16 if sr == config.CLIP_SAMPLE_RATE
                    else os.path.join(clips_dir, "native", lab, group, clip_id + ".wav"))
            if force or not os.path.exists(p16):
                mc.write_pcm16(p16, mc.resample(clip, sr, config.CLIP_SAMPLE_RATE), config.CLIP_SAMPLE_RATE)
            if pnat != p16 and (force or not os.path.exists(pnat)):
                mc.write_pcm16(pnat, clip, sr)
            rms, peak = mc.pair_core.window_levels_dbfs(clip, sr, 0.0, SEG)
            source = ("xc_bird" if lab == mc.POS else
                      "xc_same_recording" if group == "birds" else "xc_nonbird")
            rows.append({
                "clip_id": clip_id, "label": lab, "source": source, "group": group,
                "species": os.path.basename(os.path.dirname(audio_path)),
                "xc_id": xc_id, "q": q, "pair_id": f"xc{xc_id}" if paired else "",
                "paired": paired, "onset_s": round(start, 3), "src_path": audio_path, "src_sr": sr,
                "path_16k": p16, "path_native": pnat,
                "rms_dbfs": mc.pair_core.fmt(rms, 2), "peak_dbfs": mc.pair_core.fmt(peak, 2),
                "annotator": log.get("annotator", ""), "neg_status": log.get("neg_status", ""),
                "neg_tier": log.get("neg_tier", "") if lab == mc.NEG else "",
                "bandwidth_hz": log.get("bandwidth_hz", ""),
                "rec": m.get("rec", ""), "cnt": m.get("cnt", ""), "lic": m.get("lic", ""),
                "gen": m.get("gen", ""), "sp": m.get("sp", ""), "en": m.get("en", ""),
            })
    return pd.DataFrame(rows), skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", default=config.AUDIO_DIR)
    ap.add_argument("--clips-dir", default=config.CLIPS_DIR)
    ap.add_argument("--log", default=config.ANNOTATION_LOG)
    ap.add_argument("--metadata", nargs="+",
                    default=[config.BIRD_METADATA_CSV, config.STAGE1_OUTPUT_CSV, config.STAGE3B_OUTPUT_CSV])
    ap.add_argument("--exclude-ids", default=None, help="xc ids to drop, e.g. Stage 4 duplicates")
    ap.add_argument("--out-csv", default=os.path.join(config.METADATA_DIR, "Stage6out_clips.csv"))
    ap.add_argument("--force", action="store_true", help="Rewrite clips that already exist")
    args = ap.parse_args(argv)

    df, skipped = extract(args.audio_dir, args.clips_dir, args.log, args.metadata,
                          read_exclusions(args.exclude_ids), args.force)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    lines = [f"Stage 6 extract — {datetime.now().isoformat(timespec='seconds')}  code {mc.git_commit()}",
             f"clips: {len(df):,} -> {args.out_csv}", f"skipped: {skipped}"]
    if not df.empty:
        lines += ["by label/source:", df.groupby(["label", "source"]).size().to_string(),
                  f"pairs: {df.loc[df['paired'], 'pair_id'].nunique():,}",
                  f"species with a positive: {df.loc[df['label'] == mc.POS, 'species'].nunique():,}"]
    with open(os.path.join(os.path.dirname(args.out_csv), "Stage6_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return df


if __name__ == "__main__":
    main()
