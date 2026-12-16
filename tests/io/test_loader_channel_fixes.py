"""Two .mat loading fixes from CatTracker ECG (its audit of 10/12/2026):
unsigned-integer channels are auto-selected, and a channel's "start" time
is not read as its sample interval."""
from types import SimpleNamespace

import numpy as np
import pytest

from ecg.io.loaders import _detect_fs_from_mat, _pick_best_channel


def test_an_unsigned_integer_channel_is_auto_selected():
    sig = (np.sin(np.arange(5000) / 7.0) * 1000 + 2000).astype(np.uint16)
    arr, name, _keys = _pick_best_channel({"ecg_u16": sig, "time": np.arange(5000.0)}, "x")
    assert name == "ecg_u16"
    assert arr.dtype == np.float64 and arr[0] == pytest.approx(2000.0)


def test_a_channel_start_time_is_not_read_as_its_sample_interval():
    ch = SimpleNamespace(start=0.5, values=np.zeros(10))
    assert _detect_fs_from_mat({"ECG": ch}, "ECG") is None
    ch = SimpleNamespace(start=0.5, interval=0.0005, values=np.zeros(10))
    assert _detect_fs_from_mat({"ECG": ch}, "ECG") == 2000
