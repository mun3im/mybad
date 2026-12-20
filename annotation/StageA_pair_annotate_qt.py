#!/usr/bin/env python3
"""
StageA_pair_annotate_qt.py — MyBAD Pair Picker.

For each source recording, confirm one bird-positive 3-s window and, when the
recording is at least 6 s long, one bird-free 3-s window from the same file
(SEABAD_REBUILD_PLAN.md, SB-2a / §3a). Built on the MyGardenBird Qt annotator
("BirdClip Picker"), vendored unchanged in ./vendor and subclassed here, so
detection, spectrogram display, playback and queue handling are identical.

On screen:
    P box (yellow / green when selected)  bird-positive window
    N box (cyan / blue when selected)     bird-free window from the same file

Keys (in addition to the base tool's Space, Tab, Z, F, +/-, N, P, Delete):
    V   next positive candidate          C   next negative candidate
    A   place positive at view centre    M   place negative at view centre
    X   no valid negative in this file   U   negative uncertain (possible bird)
    S   save + next                      R   reject file (no usable positive)

Rule for negatives: if a bird is audible, even faint or distant, it is not a
negative. When in doubt press U: the positive is kept, the negative dropped.

Every save or reject appends a row to the annotation log (CSV), see
pair_core.LOG_FIELDS.

Non-bird files (under audio/{grasshoppers,frogs,land_mammals,bats}/) switch to
NON-BIRD mode automatically: one window labelled N at the loudest sound, no
pair. V cycles windows, M/A place one, S saves, R (or U) rejects the file if a
bird is audible.

Run:  python3 StageA_pair_annotate_qt.py [--folder DIR | --file FILE | --list PATHS.txt]
                                         [--annotator NAME] [--log CSV] [--mode auto|bird|nonbird]
"""

import argparse
import getpass
import os
import sys
from datetime import datetime

import librosa
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))

import Stage4_annotate_qt as base                      # noqa: E402
import pair_core as pc                                 # noqa: E402
from stage4_core import (                              # noqa: E402
    SEGMENT_DURATION, FREQ_MIN, annotation_path_for, compute_freq_bounds,
    compute_spectrograms, create_fixed_segments, detect_sound_blobs,
)
from stage4_queue import QueueEntry, format_summary    # noqa: E402

APP_NAME = "MyBAD Pair Picker"
TOOL_VERSION = "stageA-pair 1.0 (base MyGardenBird c15d224)"

# Dataset working directory for MyBAD development (decided 2026-12-19).
DATA_ROOT = "/Volumes/Evo/MyBAD"
DEFAULT_AUDIO_ROOT = os.path.join(DATA_ROOT, "flacs")
DEFAULT_LOG = os.path.join(DATA_ROOT, "metadata", "pair_annotation_log.csv")

# The base tool keeps session state and its crash log beside its own file;
# point both at this directory so MyBAD sessions never share state with
# MyGardenBird's.
base.STATE_FILE = os.path.join(HERE, ".stageA_state.json")
base.CRASH_LOG = os.path.join(HERE, "stageA_errors.log")

# Negative boxes are cyan/blue so the two kinds can't be mistaken at a glance.
NEG_SELECTED_PEN = pg.mkPen((90, 200, 255), width=3)
NEG_SELECTED_BRUSH = pg.mkBrush(90, 200, 255, 70)
NEG_NORMAL_PEN = pg.mkPen((0, 230, 230), width=2)
NEG_NORMAL_BRUSH = pg.mkBrush(0, 230, 230, 40)
NEG_LABEL_FILL_SELECTED = pg.mkBrush(0, 90, 170, 235)
NEG_LABEL_FILL_NORMAL = pg.mkBrush(0, 60, 80, 215)
NEG_WAVE_SPAN_SELECTED = pg.mkBrush(0, 110, 210, 60)
NEG_WAVE_SPAN_NORMAL = pg.mkBrush(0, 160, 200, 30)
NEG_WAVE_EDGE_SELECTED = pg.mkPen((0, 80, 180), width=2)
NEG_WAVE_EDGE_NORMAL = pg.mkPen((0, 150, 190), width=1)

# MyBAD's format is LOCKED at 16 kHz mono (decided 2026-12-20): every file is
# loaded at 16 kHz, so the annotator hears and sees exactly what a 16 kHz
# recorder captures. The label means "a bird is audible AT 16 kHz".
ANNOTATION_SR = 16000
LABEL_NOTE = "16 kHz: judge only what is audible here"


class PairBox(base.SegmentBox):
    """SegmentBox coloured by label."""

    def __init__(self, index, start, fmin, fmax, selected, owner, label):
        self.label = label
        super().__init__(index, start, fmin, fmax, selected, owner)

    def paint(self, painter, *_args):
        if self.label == pc.NEG:
            painter.setPen(NEG_SELECTED_PEN if self.selected else NEG_NORMAL_PEN)
            painter.setBrush(NEG_SELECTED_BRUSH if self.selected else NEG_NORMAL_BRUSH)
            painter.drawRect(self._rect)
        else:
            super().paint(painter, *_args)


class PairWaveSpan(base.WaveSpan):
    """WaveSpan coloured by label."""

    def __init__(self, index, start, selected, owner, label):
        self.label = label
        super().__init__(index, start, selected, owner)

    def set_selected(self, selected):
        if self.label != pc.NEG:
            super().set_selected(selected)
            return
        self.selected = selected
        brush = NEG_WAVE_SPAN_SELECTED if selected else NEG_WAVE_SPAN_NORMAL
        self.setBrush(brush)
        self.hoverBrush = brush
        edge = NEG_WAVE_EDGE_SELECTED if selected else NEG_WAVE_EDGE_NORMAL
        for line in self.lines:
            line.setPen(edge)
        self.update()


# ── Background workers ───────────────────────────────────────────────────────
# Same work as the base LoadWorker/DetectWorker, but the detected events are
# returned too: negative candidates are placed relative to them.
class PairLoadWorker(QtCore.QObject):
    finished = QtCore.Signal(object, int)
    failed = QtCore.Signal(str, str, int)

    def __init__(self, path, thresh, erode, dilate, generation=0):
        super().__init__()
        self.path, self.thresh = path, thresh
        self.erode, self.dilate = erode, dilate
        self.generation = generation

    @QtCore.Slot()
    def run(self):
        try:
            y, sr = librosa.load(self.path, sr=ANNOTATION_SR)
            duration = len(y) / sr
            if duration < SEGMENT_DURATION:
                self.failed.emit(self.path,
                                 f"too short ({duration:.2f}s < {SEGMENT_DURATION}s)",
                                 self.generation)
                return
            S_det, S_db_full, freqs_full = compute_spectrograms(y, sr)
            events, _mask = detect_sound_blobs(
                S_det, sr, threshold_mult=self.thresh,
                erode_cycles=self.erode, dilate_cycles=self.dilate)
            segs, bounds = create_fixed_segments(
                events, duration, S_db_full=S_db_full,
                freqs_full=freqs_full, sr=sr)
            self.finished.emit({
                "path": self.path, "y": y, "sr": sr, "duration": duration,
                "S_det": S_det, "S_db_full": S_db_full, "freqs_full": freqs_full,
                "segments": segs, "bounds": bounds, "events": events,
                "bandwidth_hz": pc.estimate_bandwidth_hz(S_db_full, freqs_full),
            }, self.generation)
        except Exception as exc:                      # noqa: BLE001
            self.failed.emit(self.path, str(exc), self.generation)


class PairDetectWorker(QtCore.QObject):
    finished = QtCore.Signal(object, int)

    def __init__(self, S_det, S_db_full, freqs_full, sr, duration,
                 thresh, erode, dilate, generation=0):
        super().__init__()
        self.S_det, self.S_db_full = S_det, S_db_full
        self.freqs_full, self.sr, self.duration = freqs_full, sr, duration
        self.thresh, self.erode, self.dilate = thresh, erode, dilate
        self.generation = generation

    @QtCore.Slot()
    def run(self):
        events, _mask = detect_sound_blobs(
            self.S_det, self.sr, threshold_mult=self.thresh,
            erode_cycles=self.erode, dilate_cycles=self.dilate)
        segs, bounds = create_fixed_segments(
            events, self.duration, S_db_full=self.S_db_full,
            freqs_full=self.freqs_full, sr=self.sr)
        self.finished.emit((segs, bounds, events), self.generation)


# ── Main window ──────────────────────────────────────────────────────────────
class PairAnnotator(base.Annotator):
    def __init__(self, folder=None, single_file=None, paths=None,
                 annotator="", log_path=DEFAULT_LOG, mode="auto", autoplay=False):
        # The base constructor gets no folder or file: it would start loading
        # before the pair state below exists. The queue is opened at the end
        # instead, once that state is in place (see also _ready).
        super().__init__(folder=None, single_file=None)
        self.labels = []
        self.events = []
        self.pos_candidates = []
        self.pos_cand_idx = 0
        self.neg_candidates = []
        self.neg_cand_idx = 0
        self.neg_status = pc.NEG_PENDING
        self.annotator = annotator
        self.log_path = log_path
        self.mode_override = mode            # "auto" = from the file's group folder
        self.autoplay = autoplay             # play the selected window on load / change
        self.mode = pc.MODE_BIRD
        self._ready = True
        self.setWindowTitle(APP_NAME)
        if paths:
            self.open_paths(paths)
        elif single_file:
            self.root_folder = os.path.dirname(single_file)
            self.entries = base.scan_folder(self.root_folder, recursive=False)
            match = [i for i, e in enumerate(self.entries)
                     if os.path.abspath(e.path) == os.path.abspath(single_file)]
            self._refresh_list()
            self.load_index(match[0] if match else 0)
        else:
            start = folder or self._last_dir()
            if start and os.path.isdir(start):
                self.open_folder(start)

    # ── UI additions ─────────────────────────────────────────────────────
    def _build_ui(self):
        super()._build_ui()
        # The base keeps its right-hand column as an unnamed layout: item 1 of
        # the central widget's row (item 0 is the file-queue panel).
        right = self.centralWidget().layout().itemAt(1).layout()
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Next pos cand (V)", self.cycle_positive),
                           ("Next neg cand (C)", self.cycle_negative),
                           ("Pos here (A)", self.place_positive_here),
                           ("Neg here (M)", self.place_negative_here),
                           ("No valid neg (X)", self.mark_no_negative),
                           ("Neg uncertain (U)", self.mark_negative_uncertain)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        right.insertLayout(right.indexOf(self.info_label), row)

        legend = QtWidgets.QLabel(
            "P (yellow) = bird present   ·   N (cyan) = bird-free, same file   ·   "
            "If any bird is audible in N, press U.   ·   Queue: 1️⃣ = P only, 2️⃣ = P + N   ·   "
            "Non-bird files (frogs, insects, mammals): one N at the loudest sound; V = next, "
            "R = reject if a bird is audible")
        legend.setWordWrap(True)
        right.insertWidget(right.indexOf(self.info_label), legend)

    def _install_shortcuts(self):
        super()._install_shortcuts()

        def bind(seq, fn):
            QtGui.QShortcut(QtGui.QKeySequence(seq), self, activated=fn)
        bind("V", self.cycle_positive)
        bind("C", self.cycle_negative)
        bind("A", self.place_positive_here)
        bind("M", self.place_negative_here)
        bind("X", self.mark_no_negative)
        bind("U", self.mark_negative_uncertain)

    # ── Queue ────────────────────────────────────────────────────────────
    # Class default, read (never assigned) during the base constructor, which
    # would otherwise auto-open the remembered folder before the pair state
    # exists. __init__ sets it on the instance once that state is ready.
    _ready = False

    def open_folder(self, folder):
        if not self._ready:
            return
        super().open_folder(folder)

    def choose_folder(self):
        start = self._last_dir() or (DEFAULT_AUDIO_ROOT if os.path.isdir(DEFAULT_AUDIO_ROOT)
                                     else os.getcwd())
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose folder of audio files", start)
        if folder:
            self.open_folder(folder)

    def open_paths(self, paths):
        """Queue an explicit file list: the selected target set plus reserve.

        Annotation is budgeted, so the queue should be the files chosen by
        species balancing (SB-1c), not every download.
        """
        existing = [p for p in (resolve_audio_path(p) for p in paths) if p]
        missing = len(paths) - len(existing)
        self.entries = [QueueEntry(p) for p in existing]
        if not self.entries:
            QtWidgets.QMessageBox.warning(self, "Empty", "None of the listed files exist.")
            return
        self.root_folder = os.path.commonpath([os.path.dirname(p) for p in existing])
        self._refresh_list()
        start = base.next_unevaluated(self.entries, -1)
        self.load_index(start if start is not None else 0)
        if missing:
            self.statusBar().showMessage(f"{missing} listed file(s) not found and skipped.", 15000)

    def _refresh_list(self):
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for i in self._visible_indices():
            item = QtWidgets.QListWidgetItem(self.entries[i].display)
            item.setData(QtCore.Qt.UserRole, i)
            if i == self.index:
                item.setBackground(QtGui.QColor(220, 240, 255))
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)

        lines = []
        if 0 <= self.index < len(self.entries):
            species_dir = os.path.dirname(self.entries[self.index].path)
            n_pos, n_neg = pc.pair_counts_in_dir(species_dir)
            lines.append(os.path.basename(species_dir))
            lines.append(f"🐦 P {n_pos}   🔇 N {n_neg}"
                         + (f"   (N yield {n_neg / n_pos:.0%})" if n_pos else ""))
        lines.append(format_summary(self.entries))
        self.summary_label.setText("\n".join(lines))

    # ── Loading ──────────────────────────────────────────────────────────
    def load_index(self, idx):
        # The base method with PairLoadWorker in place of LoadWorker.
        if not (0 <= idx < len(self.entries)):
            return
        if self.dirty and not self._confirm_discard():
            return
        self.stop_playback()
        self._retire_thread("_thread")
        self._load_generation += 1
        generation = self._load_generation

        self.index = idx
        entry = self.entries[idx]
        self._loading = True
        self.audio = None
        self.statusBar().showMessage(f"Loading {entry.name} …")
        self.info_label.setText(f"Loading {entry.name} …")

        self._thread = QtCore.QThread(self)
        self._worker = PairLoadWorker(entry.path, self.sl_thresh.value() / 100.0,
                                      self.sl_erode.value(), self.sl_dilate.value(),
                                      generation)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_pair_loaded, QtCore.Qt.QueuedConnection)
        self._worker.failed.connect(self._on_load_failed, QtCore.Qt.QueuedConnection)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    # New names, not overrides of the base _on_loaded/_on_detected: in PySide 6.12
    # a @Slot that overrides a base-class slot is invoked in the EMITTING thread
    # even over a queued connection, so it would run in the worker and touch
    # widgets off the GUI thread (verified: inherited and newly named slots are
    # queued correctly, overriding ones are not).
    @QtCore.Slot(object, int)
    def _on_pair_loaded(self, data, generation=None):
        if generation is not None and generation != self._load_generation:
            return
        self.audio = data
        path = data["path"]
        self.events = list(data["events"])
        self.pos_candidates = pc.rank_positive_candidates(
            data["segments"], data["S_db_full"], data["sr"])
        self.pos_cand_idx = 0

        self.mode = (pc.mode_for_path(path) if self.mode_override == "auto"
                     else self.mode_override)
        ann = annotation_path_for(path)
        saved = pc.read_pair_sidecar(ann) if os.path.exists(ann) else []
        if self.mode == pc.MODE_NONBIRD:
            # One window, labelled N, at the loudest detected sound (fallback:
            # loudest 3 s by RMS). No positive and no pair.
            if not self.pos_candidates:
                lw = pc.loudest_window(data["y"], data["sr"], data["duration"])
                self.pos_candidates = [lw] if lw else []
            self.neg_candidates = []
            saved_neg = next(((s, e) for s, e, lab in saved if lab == pc.NEG), None)
            pos, neg = None, saved_neg or (self.pos_candidates[0] if self.pos_candidates else None)
            self.neg_status = pc.NEG_NONBIRD if saved_neg else pc.NEG_PENDING
            note = ("loaded saved non-bird window" if saved_neg else
                    f"NON-BIRD file: {len(self.pos_candidates)} candidate window(s), loudest first")
        elif saved:
            pos = next(((s, e) for s, e, lab in saved if lab == pc.POS), None)
            neg = next(((s, e) for s, e, lab in saved if lab == pc.NEG), None)
            self._recompute_neg_candidates(pos)
            self.neg_status = pc.NEG_ACCEPTED if neg else self._no_neg_status()
            note = "loaded saved pair" if neg else "loaded saved positive"
        else:
            pos = self.pos_candidates[0] if self.pos_candidates else None
            self._recompute_neg_candidates(pos)
            neg = self._candidate_window(0)
            self.neg_status = pc.NEG_PENDING if neg else self._no_neg_status()
            note = (f"{len(self.pos_candidates)} positive / "
                    f"{len(self.neg_candidates)} negative candidate(s)")

        self._set_pair(pos, neg)
        self.selected = self._index_of(pc.NEG if self.mode == pc.MODE_NONBIRD else pc.POS)
        self.dirty = False
        self._zoomed = False
        self._draw_audio()
        self._populate_freq_combo()
        self._redraw_segments()
        self._refresh_list()
        self.setWindowTitle(f"{APP_NAME} — {path}")
        self.statusBar().showMessage(f"{os.path.basename(path)} — {note}   ({LABEL_NOTE})")
        self._loading = False
        self._maybe_autoplay()

    # ── Pair state ───────────────────────────────────────────────────────
    def _no_neg_status(self):
        dur = self.audio["duration"] if self.audio else 0.0
        return pc.NEG_SHORT if dur < pc.PAIR_MIN_DURATION else pc.NEG_NONE

    def _pair(self):
        pos = neg = None
        for seg, lab in zip(self.segments, self.labels):
            if lab == pc.NEG:
                neg = tuple(seg)
            else:
                pos = tuple(seg)
        return pos, neg

    def _index_of(self, label):
        return next((i for i, lab in enumerate(self.labels) if lab == label),
                    0 if self.segments else None)

    def _set_pair(self, pos, neg):
        """Rebuild segments/labels/bounds from a (pos, neg) pair, in time order.

        Time order matters: the base drag clamp bounds each box by its list
        neighbours, which is what stops P and N from overlapping.
        """
        items = [(tuple(w), lab) for w, lab in ((pos, pc.POS), (neg, pc.NEG)) if w is not None]
        items.sort(key=lambda it: it[0][0])
        self.segments = [w for w, _ in items]
        self.labels = [lab for _, lab in items]
        d = self.audio
        self.bounds = ([compute_freq_bounds(d["S_db_full"], d["freqs_full"], d["sr"], s, e)
                        for s, e in self.segments] if d else [])

    def _recompute_neg_candidates(self, pos):
        d = self.audio
        self.neg_candidates = (pc.propose_negative_candidates(
            d["y"], d["sr"], d["duration"], self.events, pos) if d else [])
        self.neg_cand_idx = 0

    def _candidate_window(self, idx):
        if not self.neg_candidates:
            return None
        c = self.neg_candidates[idx % len(self.neg_candidates)]
        return (c["start"], c["end"])

    def _after_pair_edit(self, select_label, message):
        self.dirty = True
        self.stop_playback()
        self.selected = self._index_of(select_label)
        self._redraw_segments()
        self._follow_selection()
        self.statusBar().showMessage(message)
        self._maybe_autoplay()

    def _maybe_autoplay(self):
        """With --autoplay, play the selected window (deferred to the event loop)."""
        if self.autoplay and self.audio and self.selected is not None:
            QtCore.QTimer.singleShot(0, self._autoplay_now)

    def _autoplay_now(self):
        if self.audio and self.selected is not None and not self.play_timer.isActive():
            self.toggle_play()

    def _view_centre_window(self):
        lo, hi = self.spec_plot.viewRange()[0]
        dur = self.audio["duration"]
        start = max(0.0, min((lo + hi) / 2.0 - SEGMENT_DURATION / 2.0, dur - SEGMENT_DURATION))
        return (start, start + SEGMENT_DURATION)

    # ── Pair actions ─────────────────────────────────────────────────────
    def cycle_positive(self):
        if not self.audio or self._loading:
            return
        if self.mode == pc.MODE_NONBIRD:
            if not self.pos_candidates:
                self.statusBar().showMessage("No candidate windows: place one with M or A.")
                return
            self.pos_cand_idx = (self.pos_cand_idx + 1) % len(self.pos_candidates)
            self._set_pair(None, self.pos_candidates[self.pos_cand_idx])
            self.neg_status = pc.NEG_PENDING
            self._after_pair_edit(pc.NEG, f"Non-bird window {self.pos_cand_idx + 1}/"
                                          f"{len(self.pos_candidates)}: no bird may be audible")
            return
        if not self.pos_candidates:
            self.statusBar().showMessage("No detected positive candidates: place one with A.")
            return
        self.pos_cand_idx = (self.pos_cand_idx + 1) % len(self.pos_candidates)
        pos = self.pos_candidates[self.pos_cand_idx]
        _old_pos, neg = self._pair()
        self._recompute_neg_candidates(pos)
        # Keep a negative that still clears the new positive; otherwise take
        # the best candidate for the new layout.
        if neg is None or pc.gap_between(pos, neg) < pc.CLEARANCE_S:
            neg = self._candidate_window(0) if self.neg_status in (pc.NEG_PENDING, pc.NEG_ACCEPTED) else None
        self._set_pair(pos, neg)
        self._after_pair_edit(pc.POS, f"Positive candidate {self.pos_cand_idx + 1}/{len(self.pos_candidates)}")

    def cycle_negative(self):
        if not self.audio or self._loading:
            return
        if self.mode == pc.MODE_NONBIRD:
            self.cycle_positive()
            return
        if self.audio["duration"] < pc.PAIR_MIN_DURATION:
            self.statusBar().showMessage(
                f"Recording shorter than {pc.PAIR_MIN_DURATION:.1f} s: positive only, no negative.")
            return
        if not self.neg_candidates:
            self.statusBar().showMessage(
                "No bird-free candidate found. Place one with M if you can hear a clean "
                "stretch, otherwise press X.")
            return
        pos, neg = self._pair()
        if neg is not None:
            self.neg_cand_idx = (self.neg_cand_idx + 1) % len(self.neg_candidates)
        c = self.neg_candidates[self.neg_cand_idx]
        self._set_pair(pos, (c["start"], c["end"]))
        self.neg_status = pc.NEG_PENDING
        tier_note = ("clear of detected sounds" if c["tier"] == pc.TIER_CLEAR else
                     "CONTAINS detected sound: accept only if it is not a bird")
        self._after_pair_edit(
            pc.NEG, f"Negative candidate {self.neg_cand_idx + 1}/{len(self.neg_candidates)} "
                    f"· tier {c['tier']} ({tier_note}) · {c['rms_dbfs']:.1f} dBFS")

    def place_positive_here(self):
        if not self.audio or self._loading:
            return
        if self.mode == pc.MODE_NONBIRD:
            self.place_negative_here()
            return
        w = self._view_centre_window()
        _pos, neg = self._pair()
        if neg is not None and pc.gap_between(w, neg) < 0:
            self.statusBar().showMessage("That would overlap the negative. Pan away from N first.")
            return
        self._set_pair(w, neg)
        self._after_pair_edit(pc.POS, f"Positive placed at {w[0]:.2f}–{w[1]:.2f} s")

    def place_negative_here(self):
        if not self.audio or self._loading:
            return
        if self.mode == pc.MODE_NONBIRD:
            w = self._view_centre_window()
            self._set_pair(None, w)
            self.neg_status = pc.NEG_PENDING
            self._after_pair_edit(pc.NEG, f"Non-bird window placed at {w[0]:.2f}–{w[1]:.2f} s")
            return
        if self.audio["duration"] < pc.PAIR_MIN_DURATION:
            self.statusBar().showMessage(
                f"Recording shorter than {pc.PAIR_MIN_DURATION:.1f} s: positive only, no negative.")
            return
        w = self._view_centre_window()
        pos, _neg = self._pair()
        if pos is not None and pc.gap_between(w, pos) < 0:
            self.statusBar().showMessage("That would overlap the positive. Pan away from P first.")
            return
        self._set_pair(pos, w)
        self.neg_status = pc.NEG_PENDING
        self._after_pair_edit(pc.NEG, f"Negative placed at {w[0]:.2f}–{w[1]:.2f} s: listen to all of it")

    def mark_no_negative(self):
        if not self.audio or self._loading:
            return
        if self.mode == pc.MODE_NONBIRD:
            self.statusBar().showMessage(
                "Non-bird file: try another window (V) or reject the file (R).")
            return
        pos, _neg = self._pair()
        self._set_pair(pos, None)
        self.neg_status = self._no_neg_status()
        self._after_pair_edit(pc.POS, "No valid negative in this file (saved as positive only)")

    def mark_negative_uncertain(self):
        if not self.audio or self._loading:
            return
        if self.mode == pc.MODE_NONBIRD:
            # A possible bird in a non-bird file's window: the file gives nothing.
            self._reject(pc.NEG_UNCERTAIN)
            return
        pos, _neg = self._pair()
        self._set_pair(pos, None)
        self.neg_status = pc.NEG_UNCERTAIN
        self._after_pair_edit(pc.POS, "Negative marked uncertain and dropped; positive kept")

    def delete_selected(self):
        if self.selected is None or not self.segments:
            return
        pos, neg = self._pair()
        if self.labels[self.selected] == pc.NEG:
            neg = None
            self.neg_status = self._no_neg_status()
        else:
            pos = None
        self._set_pair(pos, neg)
        self._after_pair_edit(pc.POS if pos else pc.NEG, "Window deleted")

    # ── Detection re-run ─────────────────────────────────────────────────
    def rerun_detection(self):
        if not self.audio:
            return
        self.stop_playback()
        self._retire_thread("_dthread")
        self._detect_generation = getattr(self, "_detect_generation", 0) + 1
        self._discarded_edits = self.dirty
        self.statusBar().showMessage("Re-running detection …")
        self._dthread = QtCore.QThread(self)
        self._dworker = PairDetectWorker(
            self.audio["S_det"], self.audio["S_db_full"], self.audio["freqs_full"],
            self.audio["sr"], self.audio["duration"],
            self.sl_thresh.value() / 100.0,
            self.sl_erode.value(), self.sl_dilate.value(),
            self._detect_generation)
        self._dworker.moveToThread(self._dthread)
        self._dthread.started.connect(self._dworker.run)
        self._dworker.finished.connect(self._on_pair_detected, QtCore.Qt.QueuedConnection)
        self._dworker.finished.connect(self._dthread.quit)
        self._dthread.start()

    @QtCore.Slot(object, int)
    def _on_pair_detected(self, result, generation=None):
        if generation is not None and generation != getattr(self, "_detect_generation", 0):
            return
        segs, _bounds, events = result
        self.events = list(events)
        self.pos_candidates = pc.rank_positive_candidates(
            segs, self.audio["S_db_full"], self.audio["sr"])
        self.pos_cand_idx = 0
        pos = self.pos_candidates[0] if self.pos_candidates else None
        self._recompute_neg_candidates(pos)
        neg = self._candidate_window(0)
        self.neg_status = pc.NEG_PENDING if neg else self._no_neg_status()
        self._set_pair(pos, neg)
        self.selected = self._index_of(pc.POS)
        self.dirty = False
        self._redraw_segments()
        note = " (previous edits discarded)" if getattr(self, "_discarded_edits", False) else ""
        self._discarded_edits = False
        self.statusBar().showMessage(
            f"{len(self.pos_candidates)} positive / {len(self.neg_candidates)} "
            f"negative candidate(s){note}")

    # ── Rendering ────────────────────────────────────────────────────────
    def _redraw_segments(self):
        for it in self.region_items:
            self.spec_plot.removeItem(it)
        for it in self.label_items:
            self.spec_plot.removeItem(it)
        for it in self.wave_items:
            self.wave_plot.removeItem(it)
        for it in self.strip_items:
            self.strip_plot.removeItem(it)
        self.region_items.clear()
        self.label_items.clear()
        self.wave_items.clear()
        self.strip_items.clear()

        if len(self.labels) != len(self.segments):
            # Only reachable through a base-class path that edits segments
            # directly; anything unlabelled is treated as a positive.
            self.labels = (self.labels + [pc.POS] * len(self.segments))[:len(self.segments)]
        if not self.segments:
            self.selected = None
        elif self.selected is None or not (0 <= self.selected < len(self.segments)):
            self.selected = 0

        for i, (start, _end) in enumerate(self.segments):
            sel = (i == self.selected)
            lab = self.labels[i]
            fmin, fmax = (self.bounds[i] if i < len(self.bounds)
                          else (FREQ_MIN, self._nyquist()))
            box = PairBox(i, start, fmin, fmax, selected=sel, owner=self, label=lab)
            self.spec_plot.addItem(box)
            self.region_items.append(box)

            label = pg.TextItem(self._badge(lab), anchor=(1, 0),
                                color=base.LABEL_TEXT_COLOR,
                                fill=self._badge_fill(lab, sel))
            label.setFont(base._label_font())
            label.setPos(start + SEGMENT_DURATION, box._visible_top())
            label.setZValue(11)
            self.spec_plot.addItem(label)
            self.label_items.append(label)

            span = PairWaveSpan(i, start, selected=sel, owner=self, label=lab)
            self.wave_plot.addItem(span)
            self.wave_items.append(span)
            strip_span = PairWaveSpan(i, start, selected=sel, owner=self, label=lab)
            self.strip_plot.addItem(strip_span)
            self.strip_items.append(strip_span)

        self._update_info()

    @staticmethod
    def _badge(label):
        return "N" if label == pc.NEG else "P"

    @staticmethod
    def _badge_fill(label, selected):
        if label == pc.NEG:
            return NEG_LABEL_FILL_SELECTED if selected else NEG_LABEL_FILL_NORMAL
        return base.LABEL_FILL_SELECTED if selected else base.LABEL_FILL_NORMAL

    def _apply_selection_highlight(self):
        for i, box in enumerate(self.region_items):
            box.set_selected(i == self.selected)
        for i, span in enumerate(self.wave_items):
            span.set_selected(i == self.selected)
        for i, span in enumerate(self.strip_items):
            span.set_selected(i == self.selected)
        for i, label in enumerate(self.label_items):
            lab = self.labels[i] if i < len(self.labels) else pc.POS
            label.fill = self._badge_fill(lab, i == self.selected)
            label.setText(self._badge(lab), color=base.LABEL_TEXT_COLOR)
            label.setFont(base._label_font())
            label.update()

    def _update_info(self):
        if not self.audio:
            self.info_label.setText("No file loaded.")
            return
        d = self.audio
        pos, neg = self._pair()
        parts = [f"file {self.index + 1}/{len(self.entries)}"]
        if self.mode == pc.MODE_NONBIRD:
            parts.append("NON-BIRD")
        if pos:
            rms, _ = pc.window_levels_dbfs(d["y"], d["sr"], *pos)
            parts.append(f"P {pos[0]:.2f}–{pos[1]:.2f}s {rms:.1f} dBFS")
        elif self.mode != pc.MODE_NONBIRD:
            parts.append("P none (A to place, R to reject)")
        if neg:
            rms, _ = pc.window_levels_dbfs(d["y"], d["sr"], *neg)
            clear = pc.min_event_clearance(neg, self.events)
            tier = pc.TIER_CLEAR if clear >= pc.CLEARANCE_S else pc.TIER_HAS_EVENTS
            gap = pc.gap_between(pos, neg) if pos else float("inf")
            gap_flag = "  ⚠gap<0.5s" if gap < pc.CLEARANCE_S else ""
            parts.append(f"N {neg[0]:.2f}–{neg[1]:.2f}s tier {tier} {rms:.1f} dBFS{gap_flag}")
        else:
            parts.append(f"N none ({self.neg_status})")
        parts.append(f"{d['sr']} Hz")
        bw = d.get("bandwidth_hz")
        if bw == bw:                                  # not NaN
            parts.append(f"bw≈{bw / 1000:.1f} kHz")
        if self.dirty:
            parts.append("•unsaved")
        self.info_label.setText(" | ".join(parts))

    # ── Save / reject ────────────────────────────────────────────────────
    def _write_annotation(self, segments, labels=None):
        """Labelled sidecar. `segments` empty writes the zero-length rejection."""
        path = self.entries[self.index].path
        txt = annotation_path_for(path)
        pos = neg = None
        for seg, lab in zip(segments, labels or [pc.POS] * len(segments)):
            if lab == pc.NEG:
                neg = tuple(seg)
            else:
                pos = tuple(seg)
        pc.write_pair_sidecar(txt, pos, neg)
        self.entries[self.index].refresh()
        self.dirty = False
        return txt

    def save_and_next(self):
        if self._loading or not self.audio or self.index < 0:
            self.statusBar().showMessage("Still loading — not saved.")
            return
        d = self.audio
        pos, neg = self._pair()
        if self.mode == pc.MODE_NONBIRD:
            if neg is None:
                self.statusBar().showMessage("No window: place one (M) or reject the file (R).")
                return
            neg_rms, _ = pc.window_levels_dbfs(d["y"], d["sr"], *neg)
            if neg_rms < pc.RMS_FLOOR_DBFS:
                self.statusBar().showMessage(
                    f"Window is near-digital silence ({neg_rms:.0f} dBFS): choose another (V). Not saved.")
                return
            self.stop_playback()
            txt = self._write_annotation(self.segments, self.labels)
            self._log("accepted", None, neg, pc.NEG_NONBIRD)
            self.statusBar().showMessage(f"Saved non-bird N → {os.path.basename(txt)}")
            self._refresh_list()
            self._advance()
            return
        if pos is None:
            self.statusBar().showMessage(
                "No positive window: place one with A, or press R to reject this file.")
            return
        if neg is not None:
            if pc.gap_between(pos, neg) < pc.CLEARANCE_S:
                self.statusBar().showMessage(
                    f"Negative is within {pc.CLEARANCE_S} s of the positive: move it, "
                    f"or press X. Not saved.")
                return
            neg_rms, _ = pc.window_levels_dbfs(d["y"], d["sr"], *neg)
            if neg_rms < pc.RMS_FLOOR_DBFS:
                self.statusBar().showMessage(
                    f"Negative is near-digital silence ({neg_rms:.0f} dBFS < "
                    f"{pc.RMS_FLOOR_DBFS:.0f}): choose another (C/M) or press X. Not saved.")
                return
            status = pc.NEG_ACCEPTED
        else:
            status = (self.neg_status
                      if self.neg_status in (pc.NEG_NONE, pc.NEG_UNCERTAIN, pc.NEG_SHORT)
                      else self._no_neg_status())
        self.stop_playback()
        txt = self._write_annotation(self.segments, self.labels)
        self._log("accepted", pos, neg, status)
        self.statusBar().showMessage(
            f"Saved P{' + N' if neg else ''} ({status}) → {os.path.basename(txt)}")
        self._refresh_list()
        self._advance()

    def reject_and_next(self):
        self._reject("")

    def _reject(self, neg_status):
        if self._loading or self.index < 0:
            self.statusBar().showMessage("Still loading — not rejected.")
            return
        self.stop_playback()
        txt = self._write_annotation([])
        self._log("rejected", None, None, neg_status)
        self.statusBar().showMessage(f"Rejected → {os.path.basename(txt)}")
        self._refresh_list()
        self._advance()

    def _log(self, decision, pos, neg, neg_status):
        path = self.entries[self.index].path
        d = self.audio if (self.audio and self.audio.get("path") == path) else None
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "annotator": self.annotator,
            "tool_version": TOOL_VERSION,
            "path": path,
            "xc_id": pc.xc_id_from_path(path),
            "species": os.path.basename(os.path.dirname(path)),
            "decision": decision,
            "neg_status": neg_status,
            "n_neg_candidates": len(self.neg_candidates) if d else "",
        }
        if d:
            row.update(sr=d["sr"], duration_s=pc.fmt(d["duration"]),
                       bandwidth_hz=pc.fmt(d.get("bandwidth_hz"), 0))
            if pos:
                rms, peak = pc.window_levels_dbfs(d["y"], d["sr"], *pos)
                row.update(pos_start=pc.fmt(pos[0]), pos_end=pc.fmt(pos[1]),
                           pos_rms_dbfs=pc.fmt(rms, 2), pos_peak_dbfs=pc.fmt(peak, 2))
            if neg and self.mode == pc.MODE_NONBIRD:
                # The window is chosen ON the loudest sound, so event clearance
                # and tier do not apply.
                rms, peak = pc.window_levels_dbfs(d["y"], d["sr"], *neg)
                row.update(neg_start=pc.fmt(neg[0]), neg_end=pc.fmt(neg[1]),
                           neg_rms_dbfs=pc.fmt(rms, 2), neg_peak_dbfs=pc.fmt(peak, 2))
            elif neg:
                rms, peak = pc.window_levels_dbfs(d["y"], d["sr"], *neg)
                clear = pc.min_event_clearance(neg, self.events)
                row.update(neg_start=pc.fmt(neg[0]), neg_end=pc.fmt(neg[1]),
                           neg_rms_dbfs=pc.fmt(rms, 2), neg_peak_dbfs=pc.fmt(peak, 2),
                           neg_event_clearance_s=pc.fmt(clear),
                           neg_tier=pc.TIER_CLEAR if clear >= pc.CLEARANCE_S else pc.TIER_HAS_EVENTS,
                           pos_neg_gap_s=pc.fmt(pc.gap_between(pos, neg)) if pos else "")
        try:
            pc.append_log_row(self.log_path, row)
        except OSError as exc:
            # The sidecar is already written, so the decision is not lost, but
            # a missing log row would silently drop provenance: say so loudly.
            QtWidgets.QMessageBox.warning(
                self, "Log not written",
                f"Saved the annotation, but could not append to the log:\n"
                f"{self.log_path}\n\n{exc}")


def parse_args():
    p = argparse.ArgumentParser(description="MyBAD pair annotator (positive + same-file negative)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--folder", default=None, help="Folder of audio files to queue (recursive)")
    src.add_argument("--file", default=None, help="Open a single file directly")
    src.add_argument("--list", default=None,
                     help="Text file of audio paths to queue, one per line ('#' comments)")
    p.add_argument("--annotator", default=getpass.getuser(),
                   help="Annotator ID written to the log (default: login name)")
    default_log = (DEFAULT_LOG if os.path.isdir(os.path.dirname(DEFAULT_LOG))
                   else os.path.join(HERE, "pair_annotation_log.csv"))
    p.add_argument("--log", default=default_log, help=f"Annotation log CSV (default: {default_log})")
    p.add_argument("--autoplay", action="store_true",
                   help="Play the selected window automatically on each file and after each "
                        "candidate change (saves a Space press per action)")
    p.add_argument("--mode", choices=["auto", "bird", "nonbird"], default="auto",
                   help="auto: non-bird mode for files under a non-bird group folder "
                        "(grasshoppers, frogs, land_mammals, bats); otherwise bird mode")
    return p.parse_args()


def resolve_audio_path(path):
    """`path`, or the same recording under another audio extension.

    Stage 3b --replace-nonnative swaps a 16 kHz '<stem>.flac' for the original
    '<stem>.mp3'/'.wav', so queues written earlier still find the file. The
    sidecar '<stem>.txt' is shared by both, so annotations carry over.
    """
    if os.path.isfile(path):
        return path
    stem = os.path.splitext(path)[0]
    for ext in (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mpeg", ".aac", ".MP3", ".WAV"):
        if os.path.isfile(stem + ext):
            return stem + ext
    return None


def read_path_list(list_file):
    with open(list_file) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]


def main():
    args = parse_args()
    base._install_excepthook()
    app = QtWidgets.QApplication(sys.argv)
    base._install_sigint(app)
    paths = read_path_list(args.list) if args.list else None
    win = PairAnnotator(folder=args.folder, single_file=args.file, paths=paths,
                        annotator=args.annotator, log_path=args.log, mode=args.mode,
                        autoplay=args.autoplay)
    win.show()
    pid = os.getpid()
    print(f"  {APP_NAME}  annotator={args.annotator}  log={args.log}", flush=True)
    print(f"  PID {pid}  —  if the window hangs:  kill {pid}   (or  kill -9 {pid})", flush=True)
    app.aboutToQuit.connect(win._save_session)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
