#!/usr/bin/env python3
"""Tests for field_tools.py against EVALUATION_RULES.md."""

import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

import field_tools as ft


class WindowLabels(unittest.TestCase):
    def test_rules(self):
        ev = [(1.0, 1.5, "bird"),        # window 0: 0.5 s overlap -> positive
              (5.9, 6.1, "bird"),        # windows 1 and 2: 0.1 s each -> ignored
              (10.0, 10.1, "bird?")]     # window 3: bird? -> ignored
        starts, lab = ft.window_labels(15.0, ev)
        self.assertEqual(list(starts), [0.0, 3.0, 6.0, 9.0, 12.0])
        self.assertEqual(list(lab), [1, -1, -1, -1, 0])

    def test_threshold_and_partial_window(self):
        _, lab = ft.window_labels(7.9, [(2.75, 3.0, "bird")])   # exactly 0.25 s
        self.assertEqual(list(lab), [1, 0])                     # 7.9 s -> 2 full windows

    def test_audacity_reader(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "x.txt")
        with open(p, "w") as f:
            f.write("1.0\t2.0\tbird\n\\\t100\t4000\n3.0\t3.5\tBird?\n4\t5\tfrog\n")
        self.assertEqual(ft.read_labels(p), [(1.0, 2.0, "bird"), (3.0, 3.5, "bird?")])
        shutil.rmtree(d)


class Scoring(unittest.TestCase):
    def test_counts_and_event_recall(self):
        ev = [(1.0, 1.5, "bird"), (7.0, 7.1, "bird")]           # second event 0.1 s long
        starts, lab = ft.window_labels(12.0, ev)                # [1, 0? , ...]
        trig = [True, False, True, True]
        c = ft.session_counts(starts, lab, trig, ev)
        self.assertEqual(c["events"], 2)
        self.assertEqual(c["events_hit"], 2)                    # short event: overlap >= its length
        m = ft.metrics(c)
        self.assertAlmostEqual(m["prop_written"], 0.75)
        self.assertAlmostEqual(c["hours"], 12 / 3600)

    def test_bootstrap_brackets_point(self):
        per = [{"n_win": 100, "hours": 0.0833, "pos": p, "neg": 100 - p, "tp": t, "fp": f,
                "trig": t + f, "trig_scored": t + f, "events": p, "events_hit": t}
               for p, t, f in [(10, 8, 3), (30, 25, 5), (5, 3, 1), (20, 17, 6)]]
        res = ft.bootstrap(per, n=500)
        v, lo, hi = res["window_recall"]
        self.assertAlmostEqual(v, 53 / 65)
        self.assertLessEqual(lo, v); self.assertGreaterEqual(hi, v)


class Agreement(unittest.TestCase):
    def test_identical_and_shifted(self):
        a = [(1.0, 1.5, "bird"), (7.0, 8.0, "bird")]
        r = ft.agreement(15.0, a, a)
        self.assertAlmostEqual(r["kappa"], 1.0); self.assertAlmostEqual(r["event_f1"], 1.0)
        b = [(1.3, 1.8, "bird")]                                 # onset within 0.5 s; second missed
        r = ft.agreement(15.0, a, b)
        self.assertAlmostEqual(r["event_f1"], 2 / 3)


class Freeze(unittest.TestCase):
    def test_refuses_changed_file(self):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "labels"))
        p = os.path.join(root, "labels", "S1__a.txt")
        with open(p, "w") as f:
            f.write("1\t2\tbird\n")
        ft.freeze_labels(root)
        with open(p, "a") as f:
            f.write("3\t4\tbird\n")
        with self.assertRaises(SystemExit):
            ft.freeze_labels(root)
        shutil.rmtree(root)


class Ingest(unittest.TestCase):
    def test_joins_chunks_at_16k(self):
        import soundfile as sf
        root = tempfile.mkdtemp()
        raw = os.path.join(root, "raw", "S1")
        os.makedirs(raw)
        for i in range(2):                                       # two 48 kHz stereo chunks
            sf.write(os.path.join(raw, f"chunk{i}.wav"), np.zeros((48000 * 2, 2), "float32"), 48000)
        csv = os.path.join(root, "sessions.csv")
        pd.DataFrame([{"session_id": "S1", "role": "test", "raw_dir": raw, "notes": ""}]).to_csv(csv, index=False)
        ft.ingest(csv, root)
        info = sf.info(os.path.join(root, "sessions", "S1.flac"))
        self.assertEqual((info.samplerate, info.channels, info.subtype), (16000, 1, "PCM_16"))
        self.assertAlmostEqual(info.duration, 4.0, places=2)
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
