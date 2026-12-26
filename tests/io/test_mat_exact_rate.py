"""A .mat file at a rate that is not whole (972 µs -> 1028.807 Hz) keeps its
times: resampled to a round rate like the .smr of the same recording."""
import h5py
import numpy as np
import pytest
import scipy.io

from ecg.io import loaders

DT = 972e-6


def _signal(n: int = 60_000) -> np.ndarray:
    return np.sin(2 * np.pi * 7.0 * np.arange(n) * DT)          # 7 Hz in true time


@pytest.fixture(params=["v5", "v7.3"])
def make(request, tmp_path):
    def _make(interval: float, x: np.ndarray) -> str:
        path = str(tmp_path / "rec.mat")
        if request.param == "v5":
            scipy.io.savemat(path, {"ECG": {"values": x, "interval": interval}})
        else:
            with h5py.File(path, "w", userblock_size=512) as f:
                f["ECG/values"], f["ECG/interval"] = x[None, :], np.array([[interval]])
            with open(path, "r+b") as f:                        # MATLAB's own header
                f.write(b"MATLAB 7.3 MAT-file".ljust(124) + b"\x00\x02IM")
        return path
    return _make


def test_times_stay_exact(make):
    x = _signal()
    sig, _ch, _keys, fs = loaders.load_mat_signal(make(DT, x), "ECG")
    assert fs == 1000.0
    assert len(sig) / fs == pytest.approx(len(x) * DT, abs=2e-3)
    t = np.arange(len(sig)) / fs
    inside = slice(100, -100)
    np.testing.assert_allclose(sig[inside], np.sin(2 * np.pi * 7.0 * t)[inside], atol=2e-3)


def test_a_session_saved_at_the_rounded_rate_keeps_its_signal(make):
    x = _signal()
    sig, _ch, _keys, fs = loaders.load_mat_signal(make(DT, x), "ECG", session_fs=1029)
    assert fs == 1029.0
    np.testing.assert_array_equal(sig, x)
    # Saved after the change, or at a rate typed by hand: the exact times.
    assert loaders.load_mat_signal(make(DT, x), "ECG", session_fs=1000)[3] == 1000.0


@pytest.mark.parametrize("interval, fs", [(5e-4, 2000.0), (float(np.float32(5e-4)), 2000.0),
                                          (float(np.float32(1e-4)), 10_000.0), (1 / 1029, 1029.0)])
def test_a_whole_rate_is_not_touched(make, interval, fs):
    x = _signal(5000)
    sig, _ch, _keys, got = loaders.load_mat_signal(make(interval, x), "ECG")
    assert got == fs
    np.testing.assert_array_equal(sig, x)


def test_a_dropout_stays_a_short_gap(make):
    x = _signal()
    x[30_000:30_500] = np.nan
    sig = loaders.load_mat_signal(make(DT, x), "ECG")[0]
    assert 480 <= int((~np.isfinite(sig)).sum()) <= 520
