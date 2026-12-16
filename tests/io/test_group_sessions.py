"""Segments of a saved session, without its file (ecg.io.group_sessions):
the beats rebuilt from the RR series give the same segments as the peaks
themselves; the windows come from the session's rows or a configuration
placed at its own Stim annotation."""
from __future__ import annotations

import numpy as np

from ecg.core.analysis import compute_segment_stats, rr_interval_series
from ecg.core.segment_plan import StimRule, config_from_rows
from ecg.io import group_sessions as gs

FS = 1000.0
BANDS = ((0.0, 0.4), (0.4, 1.5), (1.5, 5.0))


def _peaks(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    rr = 0.1 + rng.normal(0, 0.004, n)
    return np.round(np.cumsum(rr) * FS).astype(int) + 500


def _results(peaks, breaks=None):
    s = rr_interval_series(peaks, FS, breaks=breaks)
    return {"rr_ms": s["rr_ms"], "rr_t_s": s["t_s"], "rr_valid": s["valid"],
            "hr": {"rr_min_ms": 50.0, "rr_max_ms": None}}


def test_beats_rebuilt_from_the_rr_series_give_the_same_segments():
    peaks = _peaks()
    breaks = np.array([(peaks[100] + peaks[101]) // 2, (peaks[900] + peaks[901]) // 2])
    res = _results(peaks, breaks)
    b = gs.beats_from_results(res, FS)
    assert np.array_equal(b["rpeaks"], peaks)
    assert len(b["breaks"]) == 2
    got = gs.session_comparison(res, FS, [("Pre", 1, 200), ("Post", 200, 400)], BANDS)
    segs, flags, notes = got
    want = compute_segment_stats(np.zeros(0), peaks, FS, 200, 400, "Post", lf_band=BANDS[1],
                                 hf_band=BANDS[2], vlf_band=BANDS[0], rr_min_ms=50.0,
                                 rr_max_ms=float("inf"), breaks=breaks)
    for k in ("n_beats", "hr_mean", "sdnn", "rmssd", "sd1", "lf", "n_excluded"):
        assert np.isclose(segs[1][k], want[k], equal_nan=True), k
    assert "hr_block_mean" in segs[1] and len(flags) == 2 and notes == []


def test_a_window_beyond_the_analysed_beats_is_noted():
    res = _results(_peaks(n=1000))             # ~100 s of beats
    _segs, _f, notes = gs.session_comparison(res, FS, [("Post", 50, 400)], BANDS)
    assert notes and "beyond the analysed beats" in notes[0]
    assert gs.session_comparison({}, FS, [("A", 0, 1)], BANDS).startswith("no RR series")


def test_windows_from_the_session_rows_or_a_configuration():
    state = {"compare_segments": {"rows": [["Pre", 100, 200], ["Post", "200", "300"]],
                                  "stim": "200", "run": None},
             "annotations": [{"t_start": 250.0, "label": "Stim"}]}
    assert gs.session_windows(state) == ([("Pre", 100.0, 200.0), ("Post", 200.0, 300.0)],
                                         "rows saved in the session")
    state["compare_segments"]["run"] = {"rows": [["Pre", 90, 190]], "block_s": 5}
    assert gs.session_windows(state)[0] == [("Pre", 90.0, 190.0)]
    assert gs.session_block_s(state) == 5.0
    assert gs.session_windows({}) == "no Compare segments rows saved in the session"

    cfg = config_from_rows("c", [("Pre", 0, 60), ("Post", 60, 120)], 60,
                           StimRule("annotation", "stim", 1))
    windows, how = gs.session_windows(state, cfg)
    assert windows == [("Pre", 190.0, 250.0), ("Post", 250.0, 310.0)]
    assert "1st “stim” annotation" in how
    state["annotations"] = []                         # falls back on Stim at
    windows, how = gs.session_windows(state, cfg)
    assert windows[1] == ("Post", 200.0, 260.0) and "Stim at" in how
    state["compare_segments"]["stim"] = ""
    assert "not found: the 1st" in gs.session_windows(state, cfg)
    plain = config_from_rows("p", [("Pre", 0, 60)], 60)
    assert gs.session_windows(state, plain) == "no Stim at saved in the session"


def test_bands_from_the_session():
    import pandas as pd
    fd = pd.DataFrame([{"lf": 1.0}])
    fd.attrs["bands"] = [[0, 0.3], [0.3, 1.0], [1.0, 4.0]]
    assert gs.session_bands({"hrv_freq": fd}, BANDS) == ((0, 0.3), (0.3, 1.0), (1.0, 4.0))
    assert gs.session_bands({}, BANDS) == BANDS
