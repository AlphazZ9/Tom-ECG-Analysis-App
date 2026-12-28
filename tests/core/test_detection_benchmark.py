"""Detection benchmark: the peak scoring (ecg.core.peak_scoring), the
detectors' sensitivity / PPV on synthetic recordings whose beats are known
(a floor per detector: a regression such as the 250-400 bpm one fixed in
#48 fails here), and the benchmark tool end to end (tools/
detection_benchmark.py) on training examples written to a temporary folder.
"""
from __future__ import annotations

import csv

import numpy as np
import pytest
import scipy.io

from ecg.core import ml_detector
from ecg.core.models import FilterParams
from ecg.core.peak_scoring import match_peaks, pool_scores, rate_band_label, score_peaks
from tests.golden.recordings import FS, train_with_truth
from tools import detection_benchmark as bench

DUR_S = 30.0


# ── scoring ──────────────────────────────────────────────────────────────

def test_match_is_one_to_one_and_closest_first():
    ref = np.array([100, 200, 300])
    det = np.array([102, 104, 199, 260, 400])
    r, d = match_peaks(ref, det, tol_samples=5)
    assert r.tolist() == [0, 1] and d.tolist() == [0, 2]   # 104 is an extra
    assert match_peaks(ref, np.array([], dtype=int), 5)[0].size == 0


def test_score_counts_and_timing():
    fs = 1000.0
    ref = np.arange(1000, 11000, 100)                     # 100 beats
    det = np.concatenate([ref[:-3] + 2, [5050]])           # 3 missed, 1 extra, +2 ms
    s = score_peaks(ref, det, fs, tol_ms=10, edge_s=0)
    assert (s.n_ref, s.tp, s.fn, s.fp) == (100, 97, 3, 1)
    assert s.se == pytest.approx(0.97) and s.ppv == pytest.approx(97 / 98)
    assert s.err_mean_ms == pytest.approx(2.0) and s.err_median_abs_ms == pytest.approx(2.0)
    assert 0.97 < s.f1 < 0.99


def test_excluded_regions_and_edges_count_on_neither_side():
    fs = 1000.0
    ref = np.array([100, 1000, 2000, 3000, 9950])
    det = np.array([100, 1000, 2500, 2600, 3000, 9950])    # extras inside the noise
    s = score_peaks(ref, det, fs, n_samples=10_000, edge_s=0.25,
                    excluded=[(1900, 2700)])
    assert (s.tp, s.fn, s.fp) == (2, 0, 0)                 # 1000 and 3000 only


def test_pool_weighs_every_beat_and_bands():
    a = score_peaks(np.arange(0, 1000, 10), np.arange(0, 1000, 10), 1000.0, edge_s=0)
    b = score_peaks(np.arange(0, 100, 10), np.array([], dtype=int), 1000.0, edge_s=0)
    p = pool_scores([a, b])
    assert p is not None and (p.tp, p.fn, p.fp) == (100, 10, 0)
    assert p.se == pytest.approx(100 / 110)
    assert pool_scores([]) is None
    assert rate_band_label(300) == "< 350 bpm" and rate_band_label(500) == "450–550 bpm"
    assert rate_band_label(700) == "≥ 650 bpm" and rate_band_label(None) == "unknown"


# ── the detectors on known beats ─────────────────────────────────────────

# Floors: what each detector gives today on these signals, a little below.
# Wavelet (CWT) used to miss 6-20 % of these beats (P waves kept in place of
# the R, a score floor that always dropped its low tail); it is held to the
# others' floor since that was fixed.
FLOORS = {
    "auto": (0.995, 0.995),
    "sg_derivative": (0.995, 0.995),
    "envelope_max": (0.995, 0.995),
    "wavelet": (0.995, 0.995),
    "pan_tompkins": (0.995, 0.995),
}


@pytest.mark.parametrize("hr", [300, 450, 600, 700])
@pytest.mark.parametrize("noise", [0.03, 0.15])
@pytest.mark.parametrize("method", list(FLOORS))
def test_detectors_find_the_known_beats(hr: int, noise: float, method: str):
    x, truth = train_with_truth(float(hr), seed=5, noise=noise, wander=0.2,
                                premature=3, duration_s=DUR_S)
    peaks = bench.detect(x, FS, dict(FilterParams().to_dict(), detection_method=method))
    s = score_peaks(truth, peaks, FS, n_samples=len(x))
    se_min, ppv_min = FLOORS[method]
    assert s.se >= se_min, f"{method} at {hr} bpm: Se {s.se:.4f} ({s.fn} missed)"
    assert s.ppv >= ppv_min, f"{method} at {hr} bpm: PPV {s.ppv:.4f} ({s.fp} extra)"
    assert abs(s.err_mean_ms) <= 1.0, f"{method}: peaks {s.err_mean_ms:+.2f} ms off"


# ── the tool, end to end ─────────────────────────────────────────────────

@pytest.fixture
def examples(tmp_path, monkeypatch):
    """Four recordings on disk and their training examples (true peaks)."""
    d = tmp_path / "ml_training"
    monkeypatch.setattr(ml_detector, "TRAINING_DATA_DIR", d)
    for k, hr in enumerate((350.0, 450.0, 550.0, 650.0)):
        x, truth = train_with_truth(hr, seed=40 + k, noise=0.05, wander=0.1,
                                    duration_s=DUR_S)
        path = tmp_path / f"mouse{k}.mat"
        scipy.io.savemat(str(path), {"ECG": x, "fs": FS})
        ml_detector.save_training_sample(f"fp{k}", x, FS, truth, source_path=str(path))
    return d


def test_benchmark_tool_scores_every_detector(tmp_path, examples, capsys):
    out = tmp_path / "bench"
    rc = bench.main(["--examples", str(examples), "--out", str(out), "--ml-folds", "2",
                     "--methods", "auto", "envelope_max", "ml"])
    assert rc == 0
    md = (out / "benchmark.md").read_text(encoding="utf-8")
    assert "4 recordings" in md and "ML Detector (cross-validated)" in md
    rows = list(csv.DictReader(open(out / "benchmark.csv", encoding="utf-8")))
    assert len(rows) == 12
    for r in rows:
        assert r["note"] == "", r
        assert float(r["se"]) >= 0.98 and float(r["ppv"]) >= 0.98, r


def test_benchmark_tool_says_why_a_recording_is_left_out(tmp_path, examples):
    (tmp_path / "mouse0.mat").unlink()
    refs = bench.training_references(examples)
    assert len(refs) == 4
    ok = [bench.load_reference_signal(r, []) for r in refs]
    assert ok.count(False) == 1
    missing = next(r for r in refs if r.signal is None)
    assert missing.note.startswith("file not found")
    # The same file at another place: --remap finds it.
    assert bench.remap_path(r"D:\01_Expériences\a\b.mat", [("d:/01_Expériences", "/data")]) \
        == "/data/a/b.mat"


def test_moved_recordings_are_found_by_name_and_duplicates_scored_once(
        tmp_path, examples, monkeypatch):
    moved = tmp_path / "01_Experiences" / "Exp 9" / "batch"
    moved.mkdir(parents=True)
    (tmp_path / "mouse1.mat").rename(moved / "mouse1.mat")
    idx = bench.index_recordings([str(tmp_path / "01_Experiences")])
    assert bench.find_moved(r"D:\Data\batch\mouse1.mat", idx) == str(moved / "mouse1.mat")
    assert bench.find_moved("D:/Data/other.mat", idx) is None
    # The same recording added a second time under another fingerprint.
    import shutil
    shutil.copy(examples / "fp2.npz", examples / "fp2bis.npz")
    seen = []
    real = bench.run
    monkeypatch.setattr(bench, "run", lambda refs, *a, **k: seen.extend(refs) or real(refs, *a, **k))
    rc = bench.main(["--examples", str(examples), "--methods", "envelope_max",
                     "--search", str(tmp_path / "01_Experiences")])
    assert rc == 0
    assert sorted(r.fingerprint for r in seen) == ["fp0", "fp1", "fp2", "fp3"] or \
        sorted(r.fingerprint for r in seen) == ["fp0", "fp1", "fp2bis", "fp3"]


def test_saved_session_is_read_by_the_example_s_fingerprint_without_touching_it(
        tmp_path, examples, monkeypatch):
    import json

    import ecg.core.models as models
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(models, "SESSION_DIR", sessions)
    # The recording moved; its session keeps the name it was saved under.
    moved = tmp_path / "moved"
    moved.mkdir()
    (tmp_path / "mouse2.mat").rename(moved / "mouse2.mat")
    sp = sessions / "mouse2_fp2.ecgsession"
    state = {"fs": FS, "prepare_params": {"channel": "ECG", "t_start": 0.0, "t_end": 0.0},
             "noise_regions": [{"t_start": 10.0, "t_end": 12.0}]}
    sp.write_text(json.dumps({"version": 6, "fingerprint": "fp2", "state": state}))
    before = sp.read_bytes()
    refs = {r.fingerprint: r for r in bench.training_references(examples)}
    idx = bench.index_recordings([str(moved)])
    assert bench.load_reference_signal(refs["fp2"], [], idx)
    assert refs["fp2"].excluded == [(int(10 * FS), int(12 * FS))]
    assert refs["fp2"].warning == ""
    assert sp.read_bytes() == before and sp.exists()          # read only
    assert bench.load_reference_signal(refs["fp1"], [])
    assert refs["fp1"].warning.startswith("no saved session found")


def test_distinct_recordings_with_the_same_name_are_both_scored(tmp_path, examples, monkeypatch):
    import shutil
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(tmp_path / "mouse1.mat", other / "mouse1.mat")
    with np.load(examples / "fp1.npz") as d:
        data = dict(d)
    data["rpeaks"] = data["rpeaks"].copy()
    data["rpeaks"][-1] -= 1                                 # same count, same first peak
    data["source_path"] = np.str_(str(other / "mouse1.mat"))
    np.savez(examples / "fp1other.npz", **data)
    seen = []
    real = bench.run
    monkeypatch.setattr(bench, "run", lambda refs, *a, **k: seen.extend(refs) or real(refs, *a, **k))
    assert bench.main(["--examples", str(examples), "--methods", "envelope_max"]) == 0
    assert len(seen) == 5
