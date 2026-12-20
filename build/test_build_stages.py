#!/usr/bin/env python3
"""End-to-end test of build Stages 6–10 on a small synthetic MyBAD.

Run:  python3 -m unittest test_build_stages -v   (from build/)
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "positive-label-curation"))
import mybad_common as mc                               # noqa: E402
import stage6_extract_clips as s6                       # noqa: E402
import stage7_split as s7                               # noqa: E402
import stage8_balance as s8                             # noqa: E402
import stage9_audit as s9                               # noqa: E402
import stage10_manifest as s10                          # noqa: E402

pc = mc.pair_core


def tone(seconds, sr, seed):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 0.02, int(seconds * sr))).astype(np.float32)


class TestBuildStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.audio = os.path.join(d, "audio")
        cls.clips = os.path.join(d, "clips")
        cls.meta_dir = os.path.join(d, "metadata")
        os.makedirs(cls.meta_dir)
        meta_rows, nid = [], 100
        # 12 recordists x 2 bird species; most files paired, some positive-only.
        for r in range(12):
            for sp in ("Sp_One", "Sp_Two"):
                nid += 1
                path = os.path.join(cls.audio, "birds", sp, f"xc{nid}_A.flac")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                sf.write(path, tone(20, 16000, nid), 16000)
                neg = None if nid % 4 == 0 else (12.0, 15.0)
                pc.write_pair_sidecar(os.path.splitext(path)[0] + ".txt", (2.0, 5.0), neg)
                meta_rows.append({"id": nid, "rec": f"Recordist {r}", "cnt": "Malaysia",
                                  "lic": "//creativecommons.org/licenses/by-nc-sa/4.0/",
                                  "gen": "Genus", "sp": sp.lower(), "en": sp.replace("_", " ")})
        # Non-bird files at 44.1 kHz (native copy must be written).
        for k in range(8):
            nid += 1
            path = os.path.join(cls.audio, "frogs", "Frog_A", f"xc{nid}_B.mp3".replace(".mp3", ".flac"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sf.write(path, tone(10, 44100, nid), 44100)
            pc.write_pair_sidecar(os.path.splitext(path)[0] + ".txt", None, (4.0, 7.0))
            meta_rows.append({"id": nid, "rec": f"Frogger {k % 3}", "cnt": "Thailand",
                              "lic": "//creativecommons.org/licenses/by/4.0/", "en": "Frog A"})
        # One rejected file (empty sidecar) must be ignored.
        nid += 1
        rej = os.path.join(cls.audio, "birds", "Sp_One", f"xc{nid}_C.flac")
        sf.write(rej, tone(8, 16000, nid), 16000)
        open(os.path.splitext(rej)[0] + ".txt", "w").close()
        cls.meta_csv = os.path.join(cls.meta_dir, "meta.csv")
        pd.DataFrame(meta_rows).to_csv(cls.meta_csv, index=False)

        cls.df6, cls.skipped = s6.extract(cls.audio, cls.clips, None, [cls.meta_csv])
        cls.df7 = s7.split(cls.df6)
        cls.df8 = s8.balance(cls.df7)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_stage6_clips(self):
        df = self.df6
        n_birds, n_pairs = 24, 18
        self.assertEqual((df["label"] == "pos").sum(), n_birds)
        self.assertEqual((df["source"] == "xc_same_recording").sum(), n_pairs)
        self.assertEqual((df["source"] == "xc_nonbird").sum(), 8)
        self.assertEqual(df.loc[df["paired"], "pair_id"].nunique(), n_pairs)
        for p in df["path_16k"]:
            info = sf.info(p)
            self.assertEqual(info.samplerate, 16000)
            self.assertEqual(info.frames, 48000)
        nb = df[df["source"] == "xc_nonbird"].iloc[0]
        self.assertNotEqual(nb["path_native"], nb["path_16k"])
        self.assertEqual(sf.info(nb["path_native"]).samplerate, 44100)
        self.assertTrue(df["rec"].str.startswith(("Recordist", "Frogger")).all())

    def test_stage7_grouped_and_deterministic(self):
        df = self.df7
        self.assertEqual(df.groupby("split_group")["partition"].nunique().max(), 1)
        self.assertEqual(df[df["paired"]].groupby("pair_id")["partition"].nunique().max(), 1)
        again = s7.split(self.df6)
        self.assertTrue((again["partition"] == df["partition"]).all())
        self.assertEqual(s7.partition_for("same name"), s7.partition_for("same name"))
        self.assertEqual(s7.recordist_key("  Ann   Lee ", 5), "ann lee")
        self.assertEqual(s7.recordist_key(float("nan"), 5), "xc5")

    def test_stage8_one_to_one_and_pairs(self):
        sel = self.df8[self.df8["selected"]]
        counts = sel.groupby(["partition", "label"]).size().unstack(fill_value=0)
        for part, row in counts.iterrows():
            self.assertEqual(row.get("pos", 0), row.get("neg", 0), part)
        pairs = self.df8[self.df8["paired"]]
        self.assertTrue(pairs["selected"].all())
        self.assertEqual(sel[sel["paired"]].groupby("pair_id").size().min(), 2)

    def test_stage8_exclusion_takes_pair_partner(self):
        victim = self.df7[self.df7["paired"] & (self.df7["label"] == "neg")].iloc[0]
        df = s8.balance(self.df7, exclude={victim["clip_id"]})
        gone = df[df["pair_id"] == victim["pair_id"]]
        self.assertTrue(gone["excluded"].all())
        self.assertFalse(gone["selected"].any())

    def test_stage9_sample_and_report(self):
        audit = s9.sample(self.df8, n_neg=10, n_pos=5, seed=1)
        self.assertEqual((audit["label"] == "neg").sum(), 10)
        self.assertEqual((audit["label"] == "pos").sum(), 5)
        audit["verdict"] = ["n"] * len(audit)
        neg_idx = audit.index[audit["label"] == "neg"]
        audit.loc[neg_idx[0], "verdict"] = "b"
        audit.loc[neg_idx[1], "verdict"] = "u"
        lines, excl = s9.report(audit)
        self.assertIn("1/10 = 10.0%", lines[1])
        self.assertEqual(len(excl), 2 + 5)       # neg b + neg u, and every pos answered 'n'
        p, lo, hi = mc.wilson_ci(1, 10)
        self.assertTrue(lo < p < hi)

    def test_stage10_release(self):
        out = os.path.join(self.tmp.name, "release", "MyBAD_test")
        audit = s9.sample(self.df8, n_neg=4, n_pos=2, seed=2)
        audit["verdict"] = "n"
        man = s10.build(self.df8, audit, out, copy_mode="copy")
        self.assertEqual(len(man), int(self.df8["selected"].sum()))
        neg_audited = man[(man["label"] == "neg") & (man["qa_status"] != "unaudited")]
        pos_audited = man[(man["label"] == "pos") & (man["qa_status"] != "unaudited")]
        self.assertTrue((neg_audited["qa_status"] == "audit_ok").all())
        self.assertTrue((pos_audited["qa_status"] == "audit_fail").all())
        n = s10.write_checksums(out)
        self.assertEqual(n, len(man) + int((man["file_native"] != man["file_16k"]).sum()) + 1)
        s10.write_datasheet(man, out, "test")
        self.assertTrue(os.path.exists(os.path.join(out, "DATASHEET.md")))


if __name__ == "__main__":
    unittest.main()
