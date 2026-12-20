#!/usr/bin/env python3
"""Unit tests for pair_core. Run:  python3 -m unittest test_pair_core -v"""

import math
import os
import tempfile
import unittest

import numpy as np

import pair_core as pc

SR = 16000


def noise(seconds, level=0.01, seed=0):
    return np.random.default_rng(seed).normal(0.0, level, int(seconds * SR))


class TestGeometry(unittest.TestCase):
    def test_gap_between(self):
        self.assertAlmostEqual(pc.gap_between((0, 3), (4, 7)), 1.0)
        self.assertAlmostEqual(pc.gap_between((4, 7), (0, 3)), 1.0)
        self.assertLess(pc.gap_between((0, 3), (2, 5)), 0)

    def test_min_event_clearance(self):
        self.assertEqual(pc.min_event_clearance((0, 3), []), math.inf)
        events = [(5.0, 6.0, 1000, 4000), (10.0, 11.0, 1000, 4000)]
        self.assertAlmostEqual(pc.min_event_clearance((0, 3), events), 2.0)


class TestLevels(unittest.TestCase):
    def test_full_scale_sine(self):
        t = np.arange(SR) / SR
        y = np.sin(2 * np.pi * 1000 * t)
        rms, peak = pc.window_levels_dbfs(y, SR, 0.0, 1.0)
        self.assertAlmostEqual(rms, -3.01, places=1)
        self.assertAlmostEqual(peak, 0.0, places=2)

    def test_bandwidth_of_lowpassed_noise(self):
        import librosa
        from scipy.signal import butter, sosfilt
        sr = 32000
        y = np.random.default_rng(1).normal(0, 0.1, sr * 5)
        y = sosfilt(butter(12, 5000, fs=sr, output="sos"), y)
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        keep = freqs >= 200
        S_db = librosa.power_to_db(S[keep] ** 2, ref=np.max)
        bw = pc.estimate_bandwidth_hz(S_db, freqs[keep])
        self.assertTrue(4500 < bw < 7500, bw)


class TestNegativeCandidates(unittest.TestCase):
    def setUp(self):
        self.dur = 30.0
        self.y = noise(self.dur)
        self.pos = (10.0, 13.0)
        self.events = [(10.5, 12.5, 2000, 6000), (20.0, 21.0, 2000, 6000)]

    def test_short_file_gives_nothing(self):
        y = noise(5.0)
        self.assertEqual(pc.propose_negative_candidates(y, SR, 5.0, [], (0, 3)), [])

    def test_pair_minimum_is_six_and_a_half_seconds(self):
        self.assertAlmostEqual(pc.PAIR_MIN_DURATION, 6.5)
        y = noise(6.2)
        self.assertEqual(pc.propose_negative_candidates(y, SR, 6.2, [], (0, 3)), [])
        y = noise(6.6)
        cands = pc.propose_negative_candidates(y, SR, 6.6, [], (0, 3))
        self.assertTrue(cands)
        self.assertGreaterEqual(cands[0]["start"], 3.5 - 1e-9)

    def test_clearance_from_positive_and_tier1_from_events(self):
        cands = pc.propose_negative_candidates(self.y, SR, self.dur, self.events, self.pos)
        self.assertTrue(cands)
        for c in cands:
            self.assertGreaterEqual(pc.gap_between((c["start"], c["end"]), self.pos),
                                    pc.CLEARANCE_S - 1e-9)
            self.assertAlmostEqual(c["end"] - c["start"], 3.0)
            if c["tier"] == pc.TIER_CLEAR:
                self.assertGreaterEqual(pc.min_event_clearance((c["start"], c["end"]), self.events),
                                        pc.CLEARANCE_S - 1e-9)

    def test_candidates_do_not_overlap_and_tier1_first(self):
        cands = pc.propose_negative_candidates(self.y, SR, self.dur, self.events, self.pos)
        for i, a in enumerate(cands):
            for b in cands[i + 1:]:
                self.assertGreaterEqual(pc.gap_between((a["start"], a["end"]),
                                                       (b["start"], b["end"])), 0)
        tiers = [c["tier"] for c in cands]
        self.assertEqual(tiers, sorted(tiers))

    def test_louder_bird_free_stretch_ranked_first(self):
        # A broadband non-event stretch (wind/insects) at 2–5 s must outrank
        # quiet gaps: quietest-first would build the loudness confound.
        y = self.y.copy()
        y[int(2 * SR):int(5 * SR)] += noise(3.0, level=0.1, seed=7)
        cands = pc.propose_negative_candidates(y, SR, self.dur, self.events, self.pos)
        top = cands[0]
        self.assertEqual(top["tier"], pc.TIER_CLEAR)
        # gap_between is negative by the overlap length: overlap ≥ 2 s.
        self.assertLessEqual(pc.gap_between((top["start"], top["end"]), (2.0, 5.0)), -2.0,
                             "top candidate should overlap most of the loud stretch")

    def test_digital_silence_excluded(self):
        y = self.y.copy()
        y[: int(9 * SR)] = 0.0
        cands = pc.propose_negative_candidates(y, SR, self.dur, self.events, self.pos)
        for c in cands:
            self.assertGreaterEqual(c["rms_dbfs"], pc.RMS_FLOOR_DBFS)
            self.assertGreaterEqual(c["start"], 6.0 - 1e-9)


class TestNonBird(unittest.TestCase):
    def test_mode_for_path(self):
        self.assertEqual(pc.mode_for_path("/x/audio/frogs/Sp/xc1_A.mp3"), pc.MODE_NONBIRD)
        self.assertEqual(pc.mode_for_path("/x/audio/land_mammals/Sp/xc1_A.mp3"), pc.MODE_NONBIRD)
        self.assertEqual(pc.mode_for_path("/x/audio/birds/Sp/xc1_A.flac"), pc.MODE_BIRD)

    def test_loudest_window(self):
        y = noise(20.0)
        y[int(12 * SR):int(15 * SR)] += noise(3.0, level=0.2, seed=3)
        s, e = pc.loudest_window(y, SR, 20.0)
        self.assertAlmostEqual(e - s, 3.0)
        self.assertLessEqual(pc.gap_between((s, e), (12.0, 15.0)), -2.5)
        self.assertIsNone(pc.loudest_window(noise(2.0), SR, 2.0))


class TestRankPositives(unittest.TestCase):
    def test_loudest_first(self):
        hop_s = 512 / SR                                  # DISPLAY_HOP / SR
        n_frames = int(12.0 / hop_s)                      # covers both windows
        S_db = np.full((50, n_frames), -60.0)
        loud_a, loud_b = int(6.0 / hop_s), int(9.0 / hop_s)
        S_db[:, loud_a:min(loud_b, n_frames)] = -5.0
        ranked = pc.rank_positive_candidates([(0.0, 3.0), (6.0, 9.0)], S_db, SR)
        self.assertEqual(ranked[0], (6.0, 9.0))


class TestSidecarAndLog(unittest.TestCase):
    def test_roundtrip_and_time_order(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "xc1_A.txt")
            pc.write_pair_sidecar(txt, pos=(10.0, 13.0), neg=(2.0, 5.0))
            rows = pc.read_pair_sidecar(txt)
            self.assertEqual(rows, [(2.0, 5.0, "neg"), (10.0, 13.0, "pos")])

    def test_rejection_is_zero_length(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "xc1_A.txt")
            pc.write_pair_sidecar(txt, None, None)
            self.assertEqual(os.path.getsize(txt), 0)

    def test_legacy_rows_read_as_positive(self):
        with tempfile.TemporaryDirectory() as d:
            txt = os.path.join(d, "xc1_A.txt")
            with open(txt, "w") as f:
                f.write("1.0\t4.0\tbirdsong\n5.0\t8.0\n")
            labs = [lab for _s, _e, lab in pc.read_pair_sidecar(txt)]
            self.assertEqual(labs, ["pos", "pos"])

    def test_pair_counts(self):
        with tempfile.TemporaryDirectory() as d:
            pc.write_pair_sidecar(os.path.join(d, "a.txt"), (0, 3), (5, 8))
            pc.write_pair_sidecar(os.path.join(d, "b.txt"), (0, 3), None)
            pc.write_pair_sidecar(os.path.join(d, "c.txt"), None, None)
            pc.write_pair_sidecar(os.path.join(d, "a.txt.bak"), (0, 3), (5, 8))
            self.assertEqual(pc.pair_counts_in_dir(d), (2, 1))

    def test_log_append_and_latest(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "sub", "log.csv")
            pc.append_log_row(log, {"path": "/x/a.flac", "decision": "accepted", "pos_start": 1.0})
            pc.append_log_row(log, {"path": "/x/a.flac", "decision": "rejected"})
            pc.append_log_row(log, {"path": "/x/b.flac", "decision": "accepted"})
            latest = pc.load_latest_log(log)
            self.assertEqual(latest["/x/a.flac"]["decision"], "rejected")
            self.assertEqual(len(latest), 2)
            with open(log) as f:
                self.assertEqual(f.readline().strip().split(","), pc.LOG_FIELDS)

    def test_xc_id(self):
        self.assertEqual(pc.xc_id_from_path("/a/Species/xc796681_B.flac"), "xc796681")
        self.assertEqual(pc.xc_id_from_path("/a/field_rec.wav"), "")

    def test_fmt(self):
        self.assertEqual(pc.fmt(math.inf), "")
        self.assertEqual(pc.fmt(None), "")
        self.assertEqual(pc.fmt(1.23456, 2), 1.23)


if __name__ == "__main__":
    unittest.main()
