"""Group from the comparison files of each mouse: a Compare segments result
saved as Excel reads back as the very Group-sheet line the group table gets
from Compare segments, and windows that differ between files are said."""
from __future__ import annotations

import copy

import openpyxl
import pandas as pd
import pytest

from ecg.io import group_data as gd
from ecg.io import segment_export as se
from ecg.io import segment_import as si
from ecg.io.group_table import group_row
from tests.io.test_segment_export import _result


def _shifted(res: se.ComparisonResult, dt: float, subject: str, file: str) -> se.ComparisonResult:
    """The same comparison as another mouse's: its windows *dt* s later."""
    out = copy.deepcopy(res)
    for s in out.segs:
        s["t_lo"] += dt
        s["t_hi"] += dt
    out.subject, out.filepath = subject, file
    return out


def test_a_comparison_file_reads_back_as_its_group_line(tmp_path):
    res = _result(3)
    p = tmp_path / "1720M - segments.xlsx"
    se.write_xlsx(res, str(p))
    got = si.read_segment_file(str(p))
    want = group_row(res.subject, res.filepath, res.segs, res.metrics,
                     template=res.template, flags=res.flags, sex="M")
    assert got.subject == "M1" and got.file == "1720M.mat" and got.sex == "M"
    assert set(got.row) == set(want)
    for k, v in want.items():
        g = got.row[k]
        if isinstance(v, (int, float)) and v is not None and not isinstance(v, bool):
            assert g == pytest.approx(v, rel=1e-6, abs=1e-6), k
        else:
            assert (g or "") == (v or ""), k
    assert [t for t, _lo, _hi in got.windows] == ["Before", "After", "Late"]


def test_the_seg_sheets_of_the_main_export_are_read_too(tmp_path):
    res = _result(2)
    wb = openpyxl.Workbook()
    wb.active.title = "Metrics"
    se.add_sheets(wb, res)
    p = tmp_path / "export.xlsx"
    wb.save(p)
    got = si.read_segment_file(str(p))
    assert [t for t, _lo, _hi in got.windows] == ["Before", "After"]


def test_a_group_table_or_another_workbook_is_refused_with_why(tmp_path):
    g = tmp_path / "group.xlsx"
    with pd.ExcelWriter(g) as xw:
        pd.DataFrame({"subject": ["1"], "file": ["a.smr"]}).to_excel(xw, sheet_name="Animals")
    other = tmp_path / "other.xlsx"
    pd.DataFrame({"a": [1]}).to_excel(other)
    files, left = si.read_segment_files([str(g), str(other)])
    assert not files
    assert "Open Excel" in left[0] and "Compare segments" in left[1]


def test_windows_at_another_stim_agree_and_other_windows_are_said(tmp_path):
    res = _result(2)
    a, b, c = (tmp_path / f"{n}.xlsx" for n in "abc")
    se.write_xlsx(res, str(a))
    se.write_xlsx(_shifted(res, 300.0, "M2", "D:/x/1721M.mat"), str(b))
    longer = _shifted(res, 0.0, "M3", "D:/x/1722M.mat")
    longer.segs[1]["t_hi"] += 60.0
    se.write_xlsx(longer, str(c))
    files, left = si.read_segment_files([str(a), str(b), str(c)])
    assert not left
    assert files[0].notes == [] and files[1].notes == []
    assert any("After lasts" in n for n in files[2].notes)


def test_files_are_checked_against_the_group_table(tmp_path):
    res = _result(2)
    sheets: dict = {}
    gd.add_to_sheets(sheets, "M1", "M", "1720M.mat", {
        gd.SHEET_SEGMENTS: pd.DataFrame([group_row("M1", "1720M.mat", res.segs, res.metrics,
                                                   template=res.template)])})
    other = _result(2, labels=("Pre", "Stim", "Post"))
    p = tmp_path / "m2.xlsx"
    se.write_xlsx(_shifted(other, 0.0, "M2", "D:/x/1721M.mat"), str(p))
    files, _left = si.read_segment_files([str(p)], sheets[gd.SHEET_SEGMENTS])
    assert files[0].notes and "the group table" in files[0].notes[0]
    gd.add_to_sheets(sheets, files[0].subject, files[0].sex, files[0].file,
                     {gd.SHEET_SEGMENTS: files[0].line})
    assert list(gd.animals_frame(sheets)["subject"]) == ["M1", "M2"]


def test_table_windows_follow_the_segment_order():
    seg = pd.DataFrame([{"start (s) B": 10.0, "end (s) B": 20.0, "index B": 2,
                         "start (s) A": 0.0, "end (s) A": 5.0, "index A": 1}])
    assert si.table_windows(seg) == [("A", 0.0, 5.0), ("B", 10.0, 20.0)]
    assert si.window_notes([("A", 100.0, 105.0), ("B", 110.0, 120.0)],
                           si.table_windows(seg), "t") == []
