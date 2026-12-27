"""The Breathing tiles: no text cut at any window width, no endless relayout."""
from __future__ import annotations

import tkinter as tk

import pytest

import customtkinter as ctk  # type: ignore[import-untyped]

from ecg.ui import tile_flow as tf


def test_rows_are_few_and_even():
    assert tf.rows([100] * 4, 418, 6) == [[0, 1, 2, 3]]
    assert tf.rows([100] * 4, 417, 6) == [[0, 1], [2, 3]]       # not 3 + 1
    assert tf.rows([300, 100], 200, 6) == [[0], [1]]            # one wider than the strip
    assert tf.rows([], 200, 6) == []


def test_share_fills_the_row_and_serves_the_long_texts_first():
    assert tf.share([100, 100], [100, 200], 256, 6) == [100, 150]
    assert tf.share([100, 100], [100, 120], 266, 6) == [120, 140]
    assert sum(tf.share([70, 81, 93], [70, 300, 217], 500, 6)) == 500 - 12


@pytest.fixture
def root():
    from ecg.ui import ctk_compat
    ctk_compat.apply()
    try:
        r = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    yield r
    for after_id in r.tk.splitlist(r.tk.call("after", "info")):
        r.tk.call("after", "cancel", after_id)
    r.destroy()


NOTES = {
    "HR swing / breath": ("6.8", "bpm", "HR lags +28 s (r -0.42)"),
    "Breath–HR coupling": ("0.20", "", "0 = unrelated, 1 = the same swing every breath\n"
                                       "5.6 bpm at 69 % of the cycle (4719 cycles)"),
    "HF at breathing rate": ("0.28", "ms²", "peak ×3.4 the bands beside\n12 × 60 s left out: "
                                            "breathing past half the heart rate"),
    "Doubts": ("22", "", "of 22 flagged · 0 in noise\ninterval ≥ 2× the median of the ~9 around "
                         "it · burst ≥ 2.5× the median amplitude"),
}


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_no_text_is_cut_at_any_width(root, scale):
    ctk.set_widget_scaling(scale)
    try:
        # placed: its width does not depend on the window's or the screen's
        box = tk.Frame(root)
        box.pack_propagate(False)
        box.place(x=0, y=0, width=1400, height=600)
        flow = tf.TileFlow(box)
        flow.pack(fill="x")
        for title, value, unit in (("Breaths", "4877", ""), ("Rate (median)", "83", "/min"),
                                   ("Interval CV", "36.0", "%"), ("Interval RMSSD", "336", "ms"),
                                   ("Burst duration", "134", "ms")):
            flow.add(title, unit).value_label.configure(text=value)
        for title, (value, unit, note) in NOTES.items():
            t = flow.add(title, unit)
            t.value_label.configure(text=value)
            t.set_note(note)
        n_rows = []
        for width in (1880, 1400, 1000, 700, 1400):
            box.place_configure(width=width)
            for _ in range(5):
                root.update()
            fits = []
            real = flow._fit
            flow._fit = lambda: (fits.append(1), real())
            for _ in range(5):
                root.update()
            flow._fit = real
            assert not fits                             # settled, not laid out again
            assert flow.winfo_width() == width
            # It asks for no width: it cannot move a window that follows its
            # content, which would lay it out again without end (a freeze).
            assert flow.winfo_reqwidth() <= 2
            assert flow.winfo_height() >= max(t.winfo_y() + t.winfo_height()
                                              for t in flow.tiles)
            n_rows.append(len(flow.layout_rows))
            for t in flow.tiles:
                assert t.winfo_x() >= 0 and t.winfo_x() + t.winfo_width() <= width
                for lab in (t.title_label, t.value_label, t.unit_label, t.note_label):
                    if not lab.cget("text") or not lab.winfo_ismapped():
                        continue
                    inner = lab._label
                    assert inner.winfo_width() >= inner.winfo_reqwidth(), (width, lab.cget("text"))
                    assert inner.winfo_height() >= inner.winfo_reqheight(), (width, lab.cget("text"))
                    assert lab.winfo_x() + lab.winfo_width() <= t.winfo_width()
                    assert lab.winfo_y() + lab.winfo_height() <= t.winfo_height()
        assert n_rows[0] <= n_rows[2] <= n_rows[3] and n_rows[3] > 1
        assert n_rows[1] == n_rows[4]                   # widened again: back as it was
    finally:
        ctk.set_widget_scaling(1.0)
