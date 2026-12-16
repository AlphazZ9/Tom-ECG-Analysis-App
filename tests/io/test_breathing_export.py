"""The Breathing tab in the exports (ecg.io.breathing_export, P3-2): the
"Breathing (experimental)" sheet, the Metrics rows, the text report and the
Report tab's Include."""
from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from openpyxl import Workbook, load_workbook

from ecg.core.metric_table import (REPORT_BREATHING, build_metric_table, filter_table,
                                   report_module_of)
from ecg.experimental.respiration import detect_breaths
from ecg.io import breathing_export as bxp
from ecg.io.export import ExcelExporter
from ecg.ui.report_view import report_text
from tests.experimental.test_respiration import FS, _trace

SETTINGS = {"band": [150.0, 900.0], "blank_ms": [15.0, 35.0], "k": 1.5,
            "subtract": False, "tuned": True}


@pytest.fixture(scope="module")
def found():
    x, pk, t_b = _trace(dur=40.0)
    return detect_breaths(x, FS, pk), pk, t_b


def _export(found, review=(), edits=(), state="up to date"):
    res, pk, _t = found
    bx = bxp.build(res, list(review), SETTINGS, list(edits), pk, FS, t0=100.0, state=state)
    assert bx is not None
    return bx


def test_nothing_without_breaths(found):
    _res, pk, _t = found
    assert bxp.build(None, [], SETTINGS, [], pk, FS) is None


def test_summary_settings_and_one_row_per_breath(found):
    res = found[0]
    bx = _export(found)
    assert bx is not None and bx.n_breaths == res.n == len(bx.breaths)
    assert bx.summary["br_rate"] == pytest.approx(120, abs=4)
    assert set(k for k, _n, _u in bxp.SUMMARY_METRICS) <= set(bx.summary)
    assert dict(bx.settings)["EMG band"] == "150–900 Hz"
    assert dict(bx.settings)["Settings"] == "auto-tuned for this recording"
    # recording time: the trace starts at 100 s
    assert bx.breaths["t_peak_s"].iloc[0] == pytest.approx(res.t_peak[0] + 100.0, abs=1e-3)
    assert set(bx.breaths["breath_in_analysis"]) == {"yes"}
    assert not bx.notes


def test_a_noise_stretch_leaves_breaths_out(found):
    res = found[0]
    a, b = float(res.t_peak[3]) - 0.05, float(res.t_peak[5]) + 0.05
    bx = _export(found, review=[{"op": "noise", "t_start": a, "t_end": b}],
                 edits=[{"op": "noise", "t_start": a, "t_end": b}, {"op": "add", "t": 1.0}])
    assert bx is not None
    assert (bx.breaths["breath_in_analysis"] == "no").sum() == 3
    assert bx.summary["br_excluded"] == 3
    assert dict(bx.settings)["Noise stretches"].startswith("1 (")
    assert dict(bx.settings)["Edited by the user"] == "1 added, 0 removed"


def test_out_of_date_says_so(found):
    bx = _export(found, state="out of date")
    assert bx is not None and bx.state == "out of date"
    assert any("earlier R peaks" in n for n in bx.notes)
    # The heart rate of the current peaks does not go with breaths found
    # between other ones.
    assert all(bx.summary[k] != bx.summary[k] for k, _n, _u in bxp.bh.COUPLING_METRICS)
    assert bx.summary["br_n"] == bx.summary["br_n"]          # the breaths still go out


def test_out_of_date_counts_the_peaks_they_were_found_between(found):
    res, pk, _t = found
    bx = bxp.build(res, [], SETTINGS, [], pk[:-3], FS, state="out of date",
                   n_peaks=len(pk))
    assert bx is not None
    assert dict(bx.settings)["Found between"] == f"{len(pk)} R peaks"


def _sheet(bx):
    wb = Workbook()
    assert wb.active is not None
    wb.active.title = "Cover"
    ExcelExporter.add_breathing_sheet(wb, bx)
    buf = io.BytesIO()
    wb.save(buf)
    return load_workbook(io.BytesIO(buf.getvalue()))


def test_the_sheet(found):
    bx = _export(found)
    wb = _sheet(bx)
    ws = wb[bxp.SHEET]
    col_a = [c.value for c in ws["A"]]
    assert col_a[0] == "Breathing — experimental"
    assert col_a[1] == bxp.EXPERIMENTAL_NOTE
    assert "Settings" in col_a and "Summary" in col_a
    i = col_a.index("Breathing rate (median)")
    assert ws.cell(row=i + 1, column=2).value == pytest.approx(bx.summary["br_rate"])
    assert ws.cell(row=i + 1, column=3).value == "/min"
    head = col_a.index("breath")              # the per-breath table's header
    assert len(col_a) - head - 1 == bx.n_breaths
    cover = [tuple(r) for r in wb["Cover"].iter_rows(values_only=True)]
    assert cover[-1][0] == "Breathing" and "experimental" in str(cover[-1][1])


def test_no_sheet_without_breaths():
    wb = Workbook()
    ExcelExporter.add_breathing_sheet(wb, None)
    assert bxp.SHEET not in wb.sheetnames


def test_metric_rows_are_marked_experimental_and_follow_include(found):
    bx = _export(found)
    t = build_metric_table(None, breathing=bx, states={"breathing": "up to date"})
    rows = t.module_rows("breathing")
    assert [r.key for r in rows] == [f"breathing.{k}" for k, _n, _u in bxp.SUMMARY_METRICS]
    assert all("experimental" in r.note and r.state == "up to date" for r in rows)
    assert t.value("breathing.br_n") == bx.n_breaths
    assert report_module_of(rows[0]) == REPORT_BREATHING
    assert not filter_table(t, {REPORT_BREATHING: False}).module_rows("breathing")
    assert build_metric_table(None).module_rows("breathing") == []


def test_text_report_section(found):
    bx = _export(found)
    t = build_metric_table(None, breathing=bx, states={"breathing": "up to date"})
    text = report_text({}, table=t)
    assert "BREATHING — EXPERIMENTAL  [up to date]" in text
    assert "Breathing rate (median)" in text
    assert "BREATHING" not in report_text({}, table=build_metric_table(None))


def test_csv_rows_are_the_export_rows(found):
    """The Breathing tab's CSV and the Excel sheet share breath_rows."""
    res = found[0]
    rows = bxp.breath_rows(res, [], 0.0)
    assert len(rows) == res.n
    assert rows[0]["t_peak_s"] == pytest.approx(float(res.t_peak[0]), abs=1e-3)
    assert rows[0]["interval_in_analysis"] == ""
    assert bxp.breath_rows(None, [], 0.0) == []


def test_from_app_reads_the_open_recording(found):
    res, pk, _t = found
    app = SimpleNamespace(
        analysis=SimpleNamespace(breathing=res, breathing_edits=[], breathing_review=[],
                                 breathing_settings=SETTINGS),
        signal=SimpleNamespace(time=50.0 + np.arange(10) / FS, fs=FS),
        detection=SimpleNamespace(rpeaks_ok=pk),
        _breathing_state=lambda: "out of date")
    bx = bxp.from_app(app)
    assert bx is not None and bx.state == "out of date"
    assert bx.breaths["t_peak_s"].iloc[0] == pytest.approx(res.t_peak[0] + 50.0, abs=1e-3)
    app.analysis.breathing = None
    assert bxp.from_app(app) is None


def test_the_report_tab_include_decides(found):
    """The Report tab's Breathing tick: on by default when up to date, off
    leaves the breaths out and says so; out of date is off by default."""
    import tkinter as tk
    from ecg.experimental.respiration import peaks_basis
    res, pk, _t = found
    try:
        from ecg.ui.app import ECGApp
        app = ECGApp()
        app.withdraw()
    except tk.TclError:
        pytest.skip("no display")
    try:
        app.signal.fs = FS
        app.signal.time = np.arange(int(40 * FS)) / FS
        app.detection.rpeaks_ok = pk
        app.analysis.breathing = res
        app.analysis.breathing_settings = SETTINGS
        app.analysis.breathing_basis = peaks_basis(pk)
        ctrl = app.export_ctrl
        assert ctrl.report_line_states()[REPORT_BREATHING] == "up to date"
        data = ctrl.export_data()
        assert data.breathing is not None and data.breathing.n_breaths == res.n
        assert "Breathing" not in data.left_out
        app.ui.report_include[REPORT_BREATHING] = [False, "up to date"]
        data = ctrl.export_data()
        assert data.breathing is None
        assert "Breathing (experimental) (up to date)" in data.left_out
        app.ui.report_include.clear()
        app.analysis.breathing_basis = (0, 0)             # found on other peaks
        assert ctrl.report_line_states()[REPORT_BREATHING] == "out of date"
        assert ctrl.export_data().breathing is None
    finally:
        app.destroy()


def test_no_breath_has_no_include_tick(found):
    """Breaths searched for and none found: the Report line says there is
    nothing to export and its tick is off."""
    import tkinter as tk
    from ecg.experimental.respiration import peaks_basis
    _res, pk, _t = found
    try:
        from ecg.ui.app import ECGApp
        app = ECGApp()
        app.withdraw()
    except tk.TclError:
        pytest.skip("no display")
    try:
        app.signal.fs = FS
        app.signal.time = np.arange(int(40 * FS)) / FS
        app.detection.rpeaks_ok = pk
        app.analysis.breathing = SimpleNamespace(n=0, rows=lambda: [], movement=[])
        app.analysis.breathing_settings = SETTINGS
        app.analysis.breathing_basis = peaks_basis(pk)
        if getattr(app, "_report_br_result", None) is None:
            app._build_tab_report_now()
        app._refresh_report_breathing()
        assert "no breath to export" in app._report_br_result.cget("text")
        tick = app._report_include_ticks.get(REPORT_BREATHING)
        if tick is not None:
            assert not tick.get()
        assert app.export_ctrl.export_data().breathing is None
    finally:
        app.destroy()
