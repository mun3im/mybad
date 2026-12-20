#!/usr/bin/env python3
"""Offscreen smoke test of the pair annotator window on synthetic recordings.

Drives the real window (load → cycle → mark → save / reject) and checks the
sidecars and log it writes. Run:

    QT_QPA_PLATFORM=offscreen python3 test_pair_gui_smoke.py
"""

import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile as sf
from PySide6 import QtWidgets

import pair_core as pc
import StageA_pair_annotate_qt as app_mod

SR = 32000


def make_recording(path, seconds, call_times, seed=0):
    """Low noise plus frequency-swept 'calls' at the given start times."""
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.005, int(seconds * SR))
    for t0 in call_times:
        n = int(0.6 * SR)
        t = np.arange(n) / SR
        chirp = 0.4 * np.sin(2 * np.pi * (3000 * t + 2500 * t ** 2)) * np.hanning(n)
        a = int(t0 * SR)
        y[a:a + n] += chirp[: max(0, min(n, len(y) - a))]
    sf.write(path, y.astype(np.float32), SR)


def wait_loaded(win, app, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if win.audio is not None and not win._loading:
            return True
        time.sleep(0.02)
    return False


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    failures = []

    def check(cond, msg):
        print(("  ok   " if cond else "  FAIL ") + msg)
        if not cond:
            failures.append(msg)

    with tempfile.TemporaryDirectory() as d:
        app_mod.base.STATE_FILE = os.path.join(d, "state.json")   # don't touch real state
        species = os.path.join(d, "Test_Species")
        os.makedirs(species)
        make_recording(os.path.join(species, "xc100001_A.flac"), 20.0, [4.0, 4.8, 15.0])
        make_recording(os.path.join(species, "xc100002_B.flac"), 20.0, [9.0], seed=1)
        make_recording(os.path.join(species, "xc100003_C.flac"), 5.0, [1.5], seed=2)
        log = os.path.join(d, "log.csv")

        win = app_mod.PairAnnotator(folder=species, annotator="smoke", log_path=log)
        check(wait_loaded(win, app), "first file loads")

        # File 1: proposal, cycling, save.
        pos, neg = win._pair()
        check(pos is not None, "positive proposed")
        check(neg is not None, "negative proposed (20 s file)")
        check(win.labels.count("pos") == 1 and win.labels.count("neg") <= 1, "one P, at most one N")
        if pos and neg:
            check(pc.gap_between(pos, neg) >= pc.CLEARANCE_S, "proposed N clears P by 0.5 s")
        first_neg = neg
        win.cycle_negative()
        check(win._pair()[1] != first_neg or len(win.neg_candidates) == 1, "C moves to another negative")
        win.mark_negative_uncertain()
        check(win._pair()[1] is None and win.neg_status == pc.NEG_UNCERTAIN, "U drops N, status uncertain")
        win.cycle_negative()
        check(win._pair()[1] is not None and win.neg_status == pc.NEG_PENDING, "C restores a negative")
        win.save_and_next()
        rows = pc.read_pair_sidecar(os.path.join(species, "xc100001_A.txt"))
        check(sorted(lab for *_x, lab in rows) == ["neg", "pos"], "file 1 sidecar has P and N")
        check(wait_loaded(win, app), "second file loads after save")

        # File 2: X then save → positive only, none_valid.
        win.mark_no_negative()
        win.save_and_next()
        rows = pc.read_pair_sidecar(os.path.join(species, "xc100002_B.txt"))
        check([lab for *_x, lab in rows] == ["pos"], "file 2 sidecar has P only")
        check(wait_loaded(win, app), "third file loads")

        # File 3: 5 s, so no negative is offered; then reject.
        check(win._pair()[1] is None and win.neg_status == pc.NEG_SHORT, "short file: no N, not_offered_short")
        win.cycle_negative()
        check(win._pair()[1] is None, "C refuses on a short file")
        win.reject_and_next()
        check(os.path.getsize(os.path.join(species, "xc100003_C.txt")) == 0, "reject writes zero-length sidecar")

        latest = pc.load_latest_log(log)
        r1 = latest.get(os.path.join(species, "xc100001_A.flac"), {})
        r2 = latest.get(os.path.join(species, "xc100002_B.flac"), {})
        r3 = latest.get(os.path.join(species, "xc100003_C.flac"), {})
        check(r1.get("neg_status") == pc.NEG_ACCEPTED and r1.get("neg_tier") in ("1", "2"),
              "log: file 1 accepted with tier")
        check(r1.get("annotator") == "smoke" and r1.get("xc_id") == "xc100001", "log: annotator and xc_id")
        check(r1.get("pos_rms_dbfs") not in ("", None) and r1.get("neg_rms_dbfs") not in ("", None),
              "log: levels recorded")
        check(r2.get("neg_status") == pc.NEG_NONE, "log: file 2 none_valid")
        check(r3.get("decision") == "rejected", "log: file 3 rejected")
        check(win.summary_label.text().count("P 2") == 1 and "N 1" in win.summary_label.text(),
              "summary shows species P/N counts")

        win.close()

        # Non-bird mode: a file under audio/frogs/ gets one N window, no P.
        frogs = os.path.join(d, "audio", "frogs", "Test_Frog")
        os.makedirs(frogs)
        make_recording(os.path.join(frogs, "xc200001_A.flac"), 12.0, [7.0], seed=4)
        make_recording(os.path.join(frogs, "xc200002_B.flac"), 12.0, [3.0], seed=5)
        log2 = os.path.join(d, "log2.csv")
        nb = app_mod.PairAnnotator(folder=frogs, annotator="smoke", log_path=log2)
        check(wait_loaded(nb, app), "non-bird file loads")
        p_, n_ = nb._pair()
        check(nb.mode == pc.MODE_NONBIRD and p_ is None and n_ is not None, "non-bird mode: one N, no P")
        check(n_ is not None and n_[0] <= 7.3 <= n_[1], "non-bird N covers the loudest sound")
        nb.save_and_next()
        rows = pc.read_pair_sidecar(os.path.join(frogs, "xc200001_A.txt"))
        check([lab for *_x, lab in rows] == ["neg"], "non-bird sidecar has N only")
        check(wait_loaded(nb, app), "second non-bird file loads")
        nb.mark_negative_uncertain()
        check(os.path.getsize(os.path.join(frogs, "xc200002_B.txt")) == 0, "U in non-bird mode rejects the file")
        latest2 = pc.load_latest_log(log2)
        check(latest2.get(os.path.join(frogs, "xc200001_A.flac"), {}).get("neg_status") == pc.NEG_NONBIRD,
              "log: non-bird accepted status")
        check(latest2.get(os.path.join(frogs, "xc200002_B.flac"), {}).get("neg_status") == pc.NEG_UNCERTAIN,
              "log: non-bird uncertain rejection")
        nb.close()

    print(f"\n{'PASSED' if not failures else f'FAILED ({len(failures)})'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
