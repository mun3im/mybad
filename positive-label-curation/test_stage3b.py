#!/usr/bin/env python3
"""Offline tests for Stage3b_download_originals.py (downloads are simulated;
conversion uses the real ffmpeg converter).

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
    """Stand-in for download_resumable: writes a 5-s 44.1 kHz stereo original."""
    y = np.random.default_rng(0).normal(0, 0.05, (NATIVE_SR * 5, 2)).astype(np.float32)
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
        with mock.patch.object(s3b, "download_resumable", side_effect=fake_download) as m:
            s3b.main(["--metadata", self.meta, "--audio-dir", self.audio,
                      "--output-csv", self.out, "--workers", "1", *extra])
            return m.call_count

    def test_converts_to_locked_16k_mono_flac_and_drops_original(self):
        meta_rows([1]).to_csv(self.meta, index=False)
        self.assertEqual(self.run3b(), 1)
        row = pd.read_csv(self.out).iloc[0]
        self.assertTrue(row["path"].endswith("xc1_A.flac"))
        info = sf.info(row["path"])
        self.assertEqual((info.samplerate, info.channels, info.subtype), (16000, 1, "PCM_16"))
        self.assertEqual((row["orig_samplerate"], row["orig_channels"], row["orig_ext"]), (NATIVE_SR, 2, ".wav"))
        self.assertEqual(len(row["orig_sha256"]), 64)
        self.assertGreater(row["loudest3s_dbfs"], -40)
        folder = os.path.dirname(row["path"])
        self.assertEqual(sorted(os.listdir(folder)), ["xc1_A.flac"])     # original deleted

    def test_rerun_is_noop_and_missing_file_refetched(self):
        meta_rows([1, 2, 3]).to_csv(self.meta, index=False)
        self.assertEqual(self.run3b(), 3)
        self.assertEqual(self.run3b(), 0)                       # idempotent
        df = pd.read_csv(self.out)
        os.remove(df.loc[df["id"] == 2, "path"].iloc[0])
        self.assertEqual(self.run3b(), 1)                       # deleted file refetched
        self.assertEqual(len(pd.read_csv(self.out)), 3)         # still one row each

    def test_original_from_earlier_run_is_converted_not_downloaded(self):
        meta_rows([9]).to_csv(self.meta, index=False)
        flac, _orig, _g, _e = s3b.destination(meta_rows([9]).iloc[0], self.audio)
        os.makedirs(os.path.dirname(flac))
        fake_download("", os.path.splitext(flac)[0] + ".wav")   # earlier verbatim layout
        self.assertEqual(self.run3b(), 0)
        self.assertEqual(sf.info(flac).samplerate, 16000)
        self.assertFalse(os.path.exists(os.path.splitext(flac)[0] + ".wav"))

    def test_old_layout_partial_is_resumed_not_restarted(self):
        meta_rows([31]).to_csv(self.meta, index=False)
        flac, orig, _g, ext = s3b.destination(meta_rows([31]).iloc[0], self.audio)
        os.makedirs(os.path.dirname(flac))
        old = os.path.splitext(flac)[0] + ext + ".part"          # pre-lock name
        with open(old, "wb") as f:
            f.write(b"x" * 5000)
        with open(orig + ".part", "wb") as f:                   # smaller new-layout partial
            f.write(b"y" * 100)
        s3b.adopt_old_partial(orig)
        self.assertFalse(os.path.exists(old))
        self.assertEqual(os.path.getsize(orig + ".part"), 5000)   # the larger one is kept

    def test_existing_16k_flac_recorded_without_download(self):
        meta_rows([5], group="birds").to_csv(self.meta, index=False)
        flac, *_ = s3b.destination(meta_rows([5]).iloc[0], self.audio, "birds")
        os.makedirs(os.path.dirname(flac))
        sf.write(flac, np.random.default_rng(1).normal(0, 0.05, 16000 * 5), 16000, subtype="PCM_16")
        self.assertEqual(self.run3b("--group-dir", "birds"), 0)
        self.assertEqual(list(pd.read_csv(self.out)["id"]), [5])

    def test_size_cap_skips_large_downloads(self):
        rows = meta_rows([21, 22])
        rows.loc[rows["id"] == 22, "length"] = "60:00"          # ~ 330 MB expected at 44.1 kHz
        rows.to_csv(self.meta, index=False)
        self.assertEqual(self.run3b("--max-expected-mb", "50"), 1)
        self.assertEqual(list(pd.read_csv(self.out)["id"]), [21])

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
