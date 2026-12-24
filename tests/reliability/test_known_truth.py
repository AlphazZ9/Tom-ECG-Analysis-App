"""What must hold whatever the reference says: the default detection on
ordinary traces, the HRV against values known by construction, and the tools
that read recordings and sessions."""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest
import scipy.io

from tests.reliability.signals import BY_NAME, beat_times, ecg
from tools import check_past_sessions, reliability_benchmark as rb


@pytest.mark.parametrize("name", ["fs_500", "fs_1000", "fs_2000", "fs_5000", "fs_10000", "hr_300",
                                  "hr_700", "noise_10", "drift_20", "pauses"])
@pytest.mark.parametrize("method", ["auto", "wavelet"])
def test_the_main_detectors_find_every_beat(name, method):
    s = rb.run_scenario(BY_NAME[name], method, seeds=(7,))
    assert s["missed"] == 0 and s["extra"] == 0, s
    assert abs(s["err_mean_ms"]) <= 0.2 and s["err_p95_ms"] <= 1.0


def test_time_domain_hrv_is_that_of_the_beats():
    t = beat_times(300.0, sd_ms=3.0, seed=2)
    got = rb.hrv(np.round(t * 10_000).astype(np.int64), 10_000.0)
    rr = np.diff(t) * 1000.0
    assert got["rmssd_ms"] == pytest.approx(rb.rmssd_ms(t), rel=0.005)
    assert got["sdnn_ms"] == pytest.approx(np.std(rr, ddof=1), rel=0.005)
    assert got["hr_bpm"] == pytest.approx(60_000.0 / rr.mean(), rel=1e-4)


@pytest.mark.parametrize("n", [0, 1, 3])
def test_a_recording_without_beats_has_no_hrv(n):
    got = rb.hrv(np.arange(n) * 240, 2000.0)
    assert got["n_peaks"] == n and all(got[k] is None for k in rb.HRV_VALUES)


def test_lf_power_is_that_of_the_oscillation():
    t = beat_times(600.0, sd_ms=0.0, lf_ms=3.0)
    got = rb.hrv(np.round(t * 10_000).astype(np.int64), 10_000.0)
    assert got["lf_ms2"] == pytest.approx(3.0 ** 2 / 2.0, rel=0.03)    # a sine: A² / 2
    assert got["hf_ms2"] < 0.05


def test_the_tolerance_tells_a_j_wave_from_the_r():
    t = beat_times(20.0)
    on_j = rb.score_times(t, t + 0.0075, 20.0, rb.TOL_MS)
    assert on_j.tp == 0
    assert rb.score_times(t, t + 0.0075, 20.0, rb.WIDE_TOL_MS).fn == 0


def test_a_result_that_moves_is_reported():
    ref = json.loads(rb.REFERENCE.read_text(encoding="utf-8"))
    got = json.loads(json.dumps(ref))
    assert rb.differences(ref, got) == []
    got["detection"]["j_10"]["auto"]["f1"] += 30.0
    got["detection"]["fs_2000"]["sg_derivative"]["missed"] += 1
    got["hrv"]["missed_1%"]["rmssd_ms"] = 7.0
    moved = rb.differences(ref, got)
    assert [d[:3] for d in moved] == [("detection", "fs_2000 / sg_derivative", "missed"),
                                      ("detection", "j_10 / auto", "f1"),
                                      ("hrv", "missed_1%", "rmssd_ms")]
    assert "| missed_1% | rmssd_ms |" in rb.comparison_markdown(ref, got)


def test_an_annotated_recording_is_scored_where_it_is_annotated(tmp_path):
    fs, t = 2000.0, beat_times(30.0)
    scipy.io.savemat(str(tmp_path / "m1.mat"), {"ECG": ecg(t, fs, 30.0), "fs": fs})
    part = t[(t > 10) & (t < 20)]
    (tmp_path / "m1.beats.csv").write_text(
        "time_s\n" + "\n".join(f"{v:.5f}" for v in part), encoding="utf-8")
    (rec, beats, ch), = rb.annotated_pairs(tmp_path)
    row, = rb.score_annotated(rec, beats, ch, ["auto"])
    assert (row["n_beats"], row["missed"], row["extra"]) == (len(part), 0, 0)
    assert row["rmssd_ms"] == pytest.approx(row["rmssd_true_ms"], rel=0.05)


def test_past_sessions_to_check_are_listed_and_left_untouched(tmp_path):
    fs, x = 2000.0, ecg(beat_times(10.0), 2000.0, 10.0)
    files = {"with_fs": {"ECG": x, "fs": fs}, "no_fs": {"ECG": x}, "filtered": {"ECG": x, "fs": fs}}
    con = sqlite3.connect(tmp_path / "ecg_registry.db")
    con.execute("CREATE TABLE recordings (session_path TEXT, filepath TEXT)")
    for name, content in files.items():
        scipy.io.savemat(str(tmp_path / f"{name}.mat"), content)
        (tmp_path / f"{name}.ecgsession").write_text(json.dumps({"state": {
            "fs": 2000, "no_filter_mode": name != "filtered",
            "prepare_params": {"channel": "ECG", "detection_method": "auto"},
            "results": {"hr": {"mean": 500.0}}}}), encoding="utf-8")
        con.execute("INSERT INTO recordings VALUES (?, ?)", (
            f"C:\\Users\\x\\.ecg_sessions\\{name}.ecgsession", str(tmp_path / f"{name}.mat")))
    con.commit()
    con.close()
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    rows = {r["session"].split(".")[0]: r for r in check_past_sessions.check_all(tmp_path, [])}
    assert {k: r["a_verifier"] for k, r in rows.items()} == {
        "with_fs": "non", "no_fs": "oui", "filtered": "oui"}
    assert "absente" in rows["no_fs"]["raison"] and rows["filtered"]["raison"] == "Filtering ON"
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
