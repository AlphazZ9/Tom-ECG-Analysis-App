"""The real window at 1280 x 800: texts that used to be cut fit (P2-2), and
an empty figure says the first step still to do (P2-1)."""
import numpy as np
import pytest

from ecg.ui.app_delegates import middle_ellipsis
from ecg.ui.context_strip import EMPTY_NO_PEAKS, EMPTY_NO_RECORDING


def test_middle_ellipsis_keeps_start_and_extension():
    name = "benchmark_recording_mouse_12_baseline.mat"
    out = middle_ellipsis(name, lambda t: len(t) <= 16)
    assert len(out) <= 16 and "…" in out
    assert out.startswith("bench") and out.endswith("mat")
    assert middle_ellipsis("short.mat", lambda t: len(t) <= 16) == "short.mat"
    assert middle_ellipsis(name, lambda t: False) == "…mat"


@pytest.fixture
def app_1280():
    import tkinter as tk
    try:
        from ecg.ui.app import ECGApp
        app = ECGApp()
    except tk.TclError:
        pytest.skip("no display")
    app.geometry("1280x800+0+0")
    for _ in range(3):
        app.update()
    yield app
    app.destroy()


def _fits(label) -> bool:
    """The label shows its whole text: as wide and tall as it asks."""
    label.update_idletasks()
    return (label.winfo_width() >= label.winfo_reqwidth() - 1
            and label.winfo_height() >= label.winfo_reqheight() - 1)


def test_file_chip_keeps_its_text_at_1280(app_1280):
    app = app_1280
    app.signal.filepath = "/data/benchmark_recording_mouse_12_baseline_after_isoflurane.mat"
    app.signal.channel = "ECG"
    app.signal.fs = 2000.0
    app._update_topbar_filename()
    app.update()
    text = app.lbl_topbar_file.cget("text")
    assert "…" in text and "· ECG · 2000 Hz" in text
    assert text.startswith("bench")
    assert _fits(app.lbl_topbar_file)
    assert "benchmark_recording_mouse_12_baseline_after_isoflurane.mat" in app._topbar_file_tip()


def test_empty_chip_is_readable_at_1280(app_1280):
    app = app_1280
    assert app.lbl_topbar_file.cget("text") == "No file loaded"
    assert _fits(app.lbl_topbar_file)


def test_detectors_agree_note_wraps_instead_of_being_cut(app_1280):
    app = app_1280
    app.detection.rpeaks_ok = np.arange(10, 1000, 100)
    app._refresh_quality_live()
    for _ in range(3):
        app.update()
    sub = app._quality_vals["sq_agree"].sub_label
    assert sub.cget("text") == "run Check agreement"
    assert _fits(sub)
    # And inside its cell.
    cell = sub.master
    assert sub.winfo_x() + sub.winfo_width() <= cell.winfo_width() + 1


def test_empty_figures_say_the_first_step(app_1280):
    app = app_1280
    slot = app._slots["detail"]
    assert slot._is_placeholder
    assert slot._empty_text() == EMPTY_NO_RECORDING
    app.signal.raw = np.zeros(100)
    app._refresh_empty_states()
    assert slot._empty_text() == EMPTY_NO_PEAKS
    app.detection.rpeaks_ok = np.arange(10, 90, 20)
    app._refresh_empty_states()
    assert slot._empty_text() == slot._placeholder_text
    # A view of its own data keeps its text.
    app.signal.raw = None
    group = [s for s in app._slots.values() if not s._needs_recording]
    assert all(s._empty_text() == s._placeholder_text for s in group)
