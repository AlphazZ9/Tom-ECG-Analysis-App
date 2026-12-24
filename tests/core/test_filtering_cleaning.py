"""Filtering ON applies the band-pass (and notch) and no human-ECG cleaning
unless one is chosen (C2 of the reliability audit)."""
import numpy as np
import pytest

from ecg.core.filtering import filter_description
from ecg.core.models import FilterParams
from ecg.ui.signal_controller import SignalController
from tests.reliability.signals import beat_times, ecg

FS = 2000


def _bundle(monkeypatch, **over):
    import ecg.ui.signal_controller as sc
    asked = []

    class _NK:
        @staticmethod
        def ecg_clean(sig, sampling_rate, method):
            asked.append(method)
            return sig
    monkeypatch.setattr(sc, "nk", _NK)
    params = dict(FilterParams().to_dict(), fs=FS, no_filter=False, **over)
    x = ecg(beat_times(10.0), float(FS), 10.0)
    return SignalController.compute_preview_bundle(np.asarray(x), FS, params), asked


def test_no_cleaning_by_default(monkeypatch):
    bundle, asked = _bundle(monkeypatch)
    assert asked == []
    assert "band-pass" in bundle["filter_text"] and "ecg_clean" not in bundle["filter_text"]


def test_a_chosen_cleaning_is_applied_and_stated(monkeypatch):
    bundle, asked = _bundle(monkeypatch, clean_method="neurokit")
    assert asked == ["neurokit"]
    assert "ecg_clean (neurokit)" in bundle["filter_text"]


@pytest.mark.parametrize("saved, method", [
    # the old default, saved but never applied: not brought back
    ({"no_filter": True, "clean_method": "neurokit"}, "none"),
    # what the saved peaks were detected with
    ({"no_filter": False, "clean_method": "neurokit"}, "neurokit"),
    ({"no_filter": False}, "neurokit"),
    ({"no_filter": True, "clean_method": "biosppy"}, "biosppy"),
    ({"no_filter": False, "clean_method": "none"}, "none"),
    ({}, "none"),
])
def test_saved_sessions_keep_the_cleaning_they_used(saved, method):
    assert FilterParams.from_dict(saved).clean_method == method


def test_an_old_filtered_detection_is_still_described_with_its_cleaning():
    assert "ecg_clean (neurokit)" in filter_description({"no_filter": False})
