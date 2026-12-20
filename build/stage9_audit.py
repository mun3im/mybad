#!/usr/bin/env python3
"""
stage9_audit.py — BUILD_PLAN.md Stage 9: independent second-listener audit.

  sample  Draw a random sample of SELECTED clips (AUDIT_N_NEG negatives,
          AUDIT_N_POS positives), shuffled together so the listener cannot
          tell the label from the order. -> metadata/Stage9_audit.csv
  listen  Terminal tool for the second listener (run it yourself; it needs a
          keyboard and speakers). Plays each clip and records:
            b = a bird is audible   n = no bird   u = unsure   r = replay   q = quit
          The label is never shown (blind audit). Resumable.
  report  Bird contamination of negatives and bird absence in positives, with
          Wilson 95% CIs ('unsure' reported both ways). Writes
          Stage9_audit_exclusions.txt (failed or unsure clips) for
          `stage8_balance.py --exclude-clips`.

Usage:
  python stage9_audit.py sample
  python stage9_audit.py listen --auditor <id>
  python stage9_audit.py report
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

AUDIT_CSV = os.path.join(config.METADATA_DIR, "Stage9_audit.csv")
BALANCED_CSV = os.path.join(config.METADATA_DIR, "Stage8out_balanced.csv")


def sample(balanced, n_neg, n_pos, seed):
    sel = balanced[balanced["selected"].astype(bool)]
    neg = sel[sel["label"] == mc.NEG]
    pos = sel[sel["label"] == mc.POS]
    picked = pd.concat([neg.sample(min(n_neg, len(neg)), random_state=seed),
                        pos.sample(min(n_pos, len(pos)), random_state=seed)])
    picked = picked.sample(frac=1.0, random_state=seed + 1)          # mix labels
    out = picked[["clip_id", "label", "path_native", "path_16k"]].copy()
    out["verdict"], out["auditor"], out["audited_at"], out["notes"] = "", "", "", ""
    return out.reset_index(drop=True)


def report(audit):
    done = audit[audit["verdict"].isin(["b", "n", "u"])]
    lines = [f"audited: {len(done):,} of {len(audit):,}"]
    excl = []
    for lab, fail, what in ((mc.NEG, "b", "bird audible in NEGATIVES"),
                            (mc.POS, "n", "no bird in POSITIVES")):
        d = done[done["label"] == lab]
        n, k, u = len(d), int((d["verdict"] == fail).sum()), int((d["verdict"] == "u").sum())
        p, lo, hi = mc.wilson_ci(k, n)
        pc_, lo_c, hi_c = mc.wilson_ci(k + u, n)
        lines.append(f"{what}: {k}/{n} = {p:.1%} (95% CI {lo:.1%}–{hi:.1%}); "
                     f"counting {u} unsure as failures: {pc_:.1%} ({lo_c:.1%}–{hi_c:.1%})")
        excl += list(d.loc[d["verdict"].isin([fail, "u"]), "clip_id"])
    return lines, excl


def listen(path, auditor):
    import sounddevice as sd
    audit = pd.read_csv(path, dtype=str).fillna("")
    todo = audit.index[~audit["verdict"].isin(["b", "n", "u"])].tolist()
    print(f"{len(todo)} clips to audit. Keys: b = bird audible, n = no bird, u = unsure, "
          f"r = replay, q = quit (progress is saved after every clip).")
    for i, idx in enumerate(todo, 1):
        row = audit.loc[idx]
        clip = row["path_native"] if os.path.exists(row["path_native"]) else row["path_16k"]
        y, sr = mc.read_mono(clip)
        while True:
            sd.play(y, sr)
            ans = input(f"[{i}/{len(todo)}] {row['clip_id'].rsplit('_', 1)[0]}  b/n/u/r/q? ").strip().lower()
            sd.stop()
            if ans in ("b", "n", "u"):
                audit.loc[idx, ["verdict", "auditor", "audited_at"]] = \
                    [ans, auditor, datetime.now().isoformat(timespec="seconds")]
                audit.to_csv(path, index=False)
                break
            if ans == "q":
                print("Saved. Run again to continue.")
                return
            # anything else (including r) replays


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "listen", "report"])
    ap.add_argument("--balanced-csv", default=BALANCED_CSV)
    ap.add_argument("--audit-csv", default=AUDIT_CSV)
    ap.add_argument("--n-neg", type=int, default=config.AUDIT_N_NEG)
    ap.add_argument("--n-pos", type=int, default=config.AUDIT_N_POS)
    ap.add_argument("--seed", type=int, default=config.AUDIT_SEED)
    ap.add_argument("--auditor", default="")
    args = ap.parse_args(argv)

    if args.command == "sample":
        if os.path.exists(args.audit_csv):
            sys.exit(f"{args.audit_csv} exists; delete it to draw a new sample (it may hold verdicts).")
        out = sample(pd.read_csv(args.balanced_csv, low_memory=False), args.n_neg, args.n_pos, args.seed)
        out.to_csv(args.audit_csv, index=False)
        print(f"{len(out)} clips -> {args.audit_csv}  (seed {args.seed})")
    elif args.command == "listen":
        if not args.auditor:
            sys.exit("--auditor is required (the second listener's ID).")
        listen(args.audit_csv, args.auditor)
    else:
        audit = pd.read_csv(args.audit_csv, dtype=str).fillna("")
        lines, excl = report(audit)
        base = os.path.dirname(args.audit_csv)
        with open(os.path.join(base, "Stage9_audit_exclusions.txt"), "w") as f:
            f.write("# clips failed or unsure in the Stage 9 audit\n" + "\n".join(excl) + "\n")
        lines = [f"Stage 9 audit report — {datetime.now().isoformat(timespec='seconds')}  "
                 f"code {mc.git_commit()}"] + lines + [f"exclusions: {len(excl)} -> Stage9_audit_exclusions.txt"]
        with open(os.path.join(base, "Stage9_audit_report.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
