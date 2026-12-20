#!/usr/bin/env python3
"""Offline tests for Stage3b_download_originals.py (downloads are simulated).

Run:  python3 -m unittest test_stage3b -v   (from positive-label-curation/)
"""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import soundfile as sf

import Stage3b_download_originals as s3b

NATIVE_SR = 44100


def fake_download(url, out_path, *a, **k):
    """Stand-in for download_url_to_path: writes a 5-s 44.1 kHz original."""
    y = np.random.default_rng(0).normal(0, 0.05, NATIVE_SR * 5).astype(np.float32)
    sf.write(out_path, y, NATIVE_SR, format="WAV")
    return True, "", os.path.getsize(out_path), 0.01


def meta_rows(ids, group="frogs"):
    return pd.DataFrame([{"id": i, "en": "Test Frog", "q": "A", "group": group,
                          "group_dir": group, "file": f"https://example.org/{i}/download",
                          "file-name": f"XC{i}-test.wav", "smp": NATIVE_SR, "length": "0:05",
                          "lic": "//creativecommons.org/licenses/by/4.0/"} for i in ids])


class TestStage3b(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.audio, self.out = os.path.join(d, "audio"), os.path.join(d, "s3b.csv")
        self.meta = os.path.join(d, "meta.csv")

    def tearDown(self):
        self.tmp.cleanup()

    def run3b(self, *extra):
        with mock.patch.object(s3b, "download_url_to_path", side_effect=fake_download) as m:
            s3b.main(["--metadata", self.meta, "--audio-dir", self.audio,
                      "--output-csv", self.out, "--workers", "1", *extra])
            return m.call_count

    def test_fetch_then_rerun_is_noop_and_missing_file_refetched(self):
        meta_rows([1, 2, 3]).to_csv(self.meta, index=False)
        self.assertEqual(self.run3b(), 3)
        self.assertEqual(self.run3b(), 0)                       # idempotent
        df = pd.read_csv(self.out)
        self.assertEqual(sorted(df["id"]), [1, 2, 3])
        os.remove(df.loc[df["id"] == 2, "path"].iloc[0])
        self.assertEqual(self.run3b(), 1)                       # deleted file refetched
        self.assertEqual(len(pd.read_csv(self.out)), 3)         # still one row each

    def test_replace_nonnative_keeps_sidecar(self):
        meta_rows([7], group="birds").to_csv(self.meta, index=False)
        folder = os.path.join(self.audio, "birds", "Test_Frog")
        os.makedirs(folder)
        clone = os.path.join(folder, "xc7_A.flac")
        sf.write(clone, np.zeros(16000 * 5, np.float32), 16000)
        with open(os.path.join(folder, "xc7_A.txt"), "w") as f:
            f.write("1.000000\t4.000000\tpos\n")
        self.assertEqual(self.run3b("--group-dir", "birds"), 0)  # without the flag: kept
        self.assertTrue(os.path.exists(clone))
        self.assertEqual(self.run3b("--group-dir", "birds", "--replace-nonnative"), 1)
        self.assertFalse(os.path.exists(clone))
        native = os.path.join(folder, "xc7_A.wav")
        self.assertEqual(sf.info(native).samplerate, NATIVE_SR)
        self.assertTrue(os.path.exists(os.path.join(folder, "xc7_A.txt")))
        self.assertEqual(pd.read_csv(self.out)["replaced"].iloc[0], "xc7_A.flac")
        self.assertEqual(self.run3b("--group-dir", "birds", "--replace-nonnative"), 0)

    def test_adopts_unrecorded_native_file(self):
        meta_rows([9]).to_csv(self.meta, index=False)
        dest, _g, _e = s3b.destination(meta_rows([9]).iloc[0], self.audio)
        os.makedirs(os.path.dirname(dest))
        fake_download("", dest)
        self.assertEqual(self.run3b(), 0)                       # validated, not downloaded
        self.assertEqual(list(pd.read_csv(self.out)["id"]), [9])

    def test_bats_excluded_and_lock(self):
        pd.concat([meta_rows([11]), meta_rows([12], group="bats")]).to_csv(self.meta, index=False)
        self.assertEqual(self.run3b(), 1)
        self.assertEqual(list(pd.read_csv(self.out)["id"]), [11])
        with open(self.out + ".lock", "w") as f:
            f.write(str(os.getpid()))                           # a live process holds it
        with self.assertRaises(SystemExit):
            self.run3b()
        os.remove(self.out + ".lock")


if __name__ == "__main__":
    unittest.main()
