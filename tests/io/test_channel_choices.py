"""The channels offered when a file is opened (no "ECG" name assumed): every
signal channel, the analysable ones first with the most ECG-like on top, an
empty input (an unconnected Spike2 channel toggling a few ADC steps), a flat
or too short one greyed out with the reason, a MATLAB time vector left out."""
from __future__ import annotations

import numpy as np
import scipy.io

from ecg.io import loaders
from tests.io.test_spike2_loader import _FakeReader, _ecg


def _adc_noise(n: int) -> np.ndarray:
    """An unconnected input: a few 16-bit ADC steps (10 V / 65536)."""
    steps = np.random.default_rng(2).integers(-4, 4, n)
    return steps * (10 / 65536)


def test_spike2_channels_are_ordered_and_explained(monkeypatch, tmp_path):
    reader = _FakeReader([
        ("HR", 2000.0, _adc_noise(2000 * 60)),
        ("rec", 2000.0, 0.01 * np.random.default_rng(1).standard_normal(2000 * 60)),
        ("BIP", 2000.0, _ecg(2000.0, 60)),
        ("Short", 2000.0, _ecg(2000.0, 2)),
        ("Flat", 2000.0, np.zeros(2000 * 60)),
    ])
    monkeypatch.setattr(loaders, "_spike2_reader", lambda _p: reader)
    path = tmp_path / "rec.smr"
    path.write_bytes(b"\x05\x00(C) CED 87")

    out = loaders.list_channel_choices(str(path))
    by = {c["name"]: c for c in out}
    assert [c["name"] for c in out][:2] == ["BIP", "rec"]
    assert by["BIP"]["analysable"] and by["BIP"]["ecg_score"] > 20
    assert by["rec"]["analysable"] and by["rec"]["ecg_score"] < 20
    assert not by["HR"]["analysable"] and "empty input" in by["HR"]["reason"]
    assert not by["Flat"]["analysable"] and by["Flat"]["reason"] == "flat"
    assert not by["Short"]["analysable"] and "too short" in by["Short"]["reason"]
    assert by["BIP"]["fs"] == 2000.0 and by["BIP"]["duration_s"] == 60.0


def test_matlab_variables_are_listed_without_the_time_vector(tmp_path):
    fs = 2000.0
    path = tmp_path / "rec.mat"
    scipy.io.savemat(path, {
        "ECG_lead": _ecg(fs, 30), "Resp": np.sin(np.arange(int(fs * 30)) / 300.0),
        "time": np.arange(int(fs * 30)) / fs, "fs": fs, "Empty": np.zeros(int(fs * 30)),
    })
    out = loaders.list_channel_choices(str(path))
    names = [c["name"] for c in out]
    assert "time" not in names and "fs" not in names
    assert names[0] == "ECG_lead"
    by = {c["name"]: c for c in out}
    assert by["Resp"]["analysable"] and not by["Empty"]["analysable"]


def test_a_channel_that_cannot_be_read_is_greyed_out_not_fatal():
    e = loaders._channel_entry("Broken", 2000.0, 2000 * 60, [])
    assert not e["analysable"] and e["reason"] == "could not be read"
