"""Compare segments exports: one source for the metric table, quality,
blocks, RR and Poincaré, written to Excel, CSV, the clipboard and Prism, and
added to the main Excel / Prism exports."""
from __future__ import annotations

import numpy as np
import openpyxl
import pandas as pd
import pytest

from ecg.core.analysis import compare_segments, compute_segment_stats
from ecg.core.segment_plan import PAIRWISE, quality_flags, reference_comparators
from ecg.io import segment_export as se

FS = 1000.0
METRICS = [("n_beats", "Beats", ""), ("hr_mean", "Mean HR", "bpm"),
           ("sd1", "Poincaré SD1", "ms"), ("lf_hf", "LF/HF", "")]


def _result(n_segs: int = 2, labels=("Before", "After", "Late")) -> se.ComparisonResult:
    rng = np.random.default_rng(3)
    rr = np.r_[130 + 3 * rng.standard_normal(1500), 115 + 1.5 * rng.standard_normal(1500),
               120 + 2 * rng.standard_normal(1500)]
    rp = (np.r_[0, np.cumsum(np.round(rr))] + 500).astype(int)
    sig = np.zeros(rp[-1] + 1000)
    edges = [rp[0] / FS, rp[1500] / FS, rp[3000] / FS, rp[-1] / FS]
    segs = [compute_segment_stats(sig, rp, FS, edges[k] + 1, edges[k + 1] - 1, labels[k])
            for k in range(n_segs)]
    cmps = [compare_segments(segs[0], s) for s in segs[1:]]
    return se.ComparisonResult(
        segs=segs, metrics=METRICS, cmps=cmps, flags=quality_flags(segs),
        template="Before / after, 5 min", subject="M1", filepath="D:/x/1720M.mat",
        event=(200.0, 210.0), artefact_margin_s=30.0, block_s=10.0,
        lf_band=(0.4, 1.5), hf_band=(1.5, 5.0))


def test_comparison_frame_has_each_segment_and_its_delta_to_the_first():
    res = _result(3)
    df = se.comparison_frame(res)
    assert list(df.columns) == ["Metric", "Before", "After", "Late",
                                "Δ% Before→After", "Δ% Before→Late"]
    assert list(df["Metric"]) == ["Beats", "Mean HR (bpm)", "Poincaré SD1 (ms)", "LF/HF"]
    hr = df.set_index("Metric").loc["Mean HR (bpm)"]
    assert hr["Δ% Before→After"] == pytest.approx(100 * (hr["After"] - hr["Before"]) / hr["Before"])
    assert se.delta_pct(0.0, 5.0) != se.delta_pct(0.0, 5.0)        # NaN on a zero reference


def test_delta_frame_has_the_main_measures_per_pair():
    res = _result(3)
    df = se.delta_frame(res)
    # Beats is a count, not a main measure; no unit: these are percentages.
    assert list(df.columns) == ["Metric", "After vs Before", "Late vs Before"]
    assert list(df["Metric"]) == ["Mean HR", "Poincaré SD1", "LF/HF"]
    full = se.comparison_frame(res).set_index("Metric")
    got = df.set_index("Metric")
    assert got.loc["Mean HR", "Late vs Before"] == pytest.approx(
        full.loc["Mean HR (bpm)", "Δ% Before→Late"])


def test_delta_frame_follows_the_comparators():
    res = _result(3)
    res.comparators = reference_comparators(3, PAIRWISE)
    assert list(se.delta_frame(res).columns) == ["Metric", "After vs Before", "Late vs After"]


def test_one_segment_has_no_delta_sheet_or_table(tmp_path):
    res = _result(1)
    assert se.delta_frame(res).shape[1] == 1
    path = tmp_path / "one.xlsx"
    se.write_xlsx(res, str(path))
    assert "Δ %" not in pd.read_excel(path, sheet_name=None)
    assert se.DELTA_TITLE not in [t[0] for t in se.prism_tables(res)]


def test_prism_delta_tables(tmp_path):
    from ecg.io.prism_template import read_tables, recording_tables
    res = _result(3)
    specs = {t[0]: t for t in recording_tables(res)}
    titles = list(specs)
    assert titles[:2] == ["Comparison", se.DELTA_TITLE]
    summary = specs[se.DELTA_TITLE][1]
    assert list(summary.index) == ["Mean HR", "Poincaré SD1", "LF/HF"]
    hr = specs["Δ % Mean HR"][1]
    assert list(hr.index) == ["M1"] and list(hr.columns) == ["After vs Before", "Late vs Before"]
    assert hr.iloc[0, 1] == pytest.approx(summary.loc["Mean HR", "Late vs Before"])
    # After the metric tables, before the RR series.
    assert titles.index("Δ % Mean HR") > titles.index("LF/HF")
    assert titles.index("Δ % LF/HF") < titles.index("HR block means (bpm)")
    path = tmp_path / "d.pzfx"
    se.write_pzfx(res, str(path))
    assert {"Δ % (main metrics)", "Δ % Mean HR", "Δ % LF/HF"} <= set(read_tables(str(path)))


def test_prism_delta_along_all_segments():
    from ecg.io.prism_template import recording_tables
    res = _result(3)
    specs = dict(t[:2] for t in recording_tables(res))
    course = specs["Δ % Mean HR" + se.COURSE_SUFFIX]
    # Before at 0 %, then After and Late in % of Before: the Pre / Stim / Post graph.
    assert list(course.columns) == ["Before", "After", "Late"] and list(course.index) == ["M1"]
    assert course.iloc[0, 0] == 0.0
    assert course.iloc[0, 2] == pytest.approx(specs["Δ % Mean HR"].iloc[0, 1])
    titles = list(specs)
    assert titles.index("Δ % LF/HF") < titles.index("Δ % Mean HR" + se.COURSE_SUFFIX)
    # Not with each segment against the previous one, nor with one comparison.
    res.comparators = reference_comparators(3, PAIRWISE)
    assert not [t for t, *_ in recording_tables(res) if t.endswith(se.COURSE_SUFFIX)]
    assert not [t for t, *_ in recording_tables(_result(2)) if t.endswith(se.COURSE_SUFFIX)]


def test_tsv_is_the_same_table():
    res = _result()
    lines = se.comparison_tsv(res).split("\n")
    assert lines[0].split("\t") == ["Metric", "Before", "After", "Δ% Before→After"]
    assert len(lines) == 1 + len(METRICS)
    beats = lines[1].split("\t")
    assert beats[0] == "Beats" and float(beats[1]) == res.segs[0]["n_beats"]


def test_xlsx_holds_every_sheet_and_the_summary(tmp_path):
    res = _result(3)
    path = tmp_path / "cmp.xlsx"
    se.write_xlsx(res, str(path), exported_at="2026-11-06 12:00")
    book = pd.read_excel(path, sheet_name=None)
    assert list(book)[:5] == ["Comparison", "Δ %", "Quality", "Summary", "Blocks"]
    assert {"RR Before", "RR Late", "Poincaré After"} <= set(book)
    summary = dict(zip(book["Summary"]["Item"], book["Summary"]["Value"]))
    assert summary["Template"] == "Before / after, 5 min" and summary["Reference"] == "Before"
    assert summary["Event (s)"] == "200–210" and "Before vs After" in summary
    assert len(book["Quality"]) == 3 and set(book["Quality"]["QC"]) <= {"ok"} | set(
        "; ".join(f) for f in res.flags)
    assert len(book["Poincaré Before"]) == len(res.segs[0]["pairs_x"])


def test_csv_is_the_metric_table(tmp_path):
    res = _result()
    path = tmp_path / "cmp.csv"
    se.write_csv(res, str(path))
    assert list(pd.read_csv(path).columns) == list(se.comparison_frame(res).columns)


def test_sheet_names_are_valid_and_unique():
    used: "set[str]" = set()
    a = se._sheet_name("RR Post 0/5 [late]: a very long segment label", used)
    b = se._sheet_name("RR Post 0/5 [late]: a very long segment label", used)
    assert len(a) <= 31 and len(b) <= 31 and a != b
    assert not set('[]:*?/\\') & set(a + b)


def test_added_to_the_main_workbook_without_clashing():
    wb = openpyxl.Workbook()
    wb.active.title = "Seg Comparison"                        # a name already taken
    n = se.add_sheets(wb, _result(), exported_at="x")
    titles = [ws.title for ws in wb.worksheets]
    assert n == 5 + 2 + 2 and len(set(t.lower() for t in titles)) == len(titles)
    ws = wb[titles[1]]                                        # the comparison, renamed
    # The Excel sheet only has a Family column after Metric (CSV / Prism: not).
    assert [c.value for c in ws[1]][:4] == ["Metric", "Family", "Before", "After"]
    # The first row is Beats: how much data, not a heart rate.
    assert ws.cell(row=2, column=1).value == "Beats"
    assert ws.cell(row=2, column=2).value == "Data analysed"


def test_prism_file_reads_back(tmp_path):
    pzfx = pytest.importorskip("pzfx")
    res = _result(3)
    path = tmp_path / "cmp.pzfx"
    n = se.write_pzfx(res, str(path), exported_at="x")
    tables = pzfx.read_pzfx(str(path))
    names = list(tables) if isinstance(tables, dict) else None
    from ecg.io.prism_template import recording_tables
    # + the Δ % of the main measures (Mean HR, SD1, LF/HF; not Beats), per
    # pair and along all the segments (one reference: Before)
    assert n == len(recording_tables(res)) == len(se.prism_tables(res)) + len(METRICS) + 3 + 3
    if names is not None:
        assert "Comparison" in names and "HR block means (bpm)" in names
        assert "RR Late" in names and "Poincaré Before" in names


def test_prism_tables_xy_and_column_kinds():
    specs = {name: (df, xc, rn) for name, df, xc, rn in se.prism_tables(_result())}
    df, xc, rn = specs["Comparison"]
    assert xc == 0 and rn and list(df.columns) == ["Before", "After"]
    assert list(df.index) == ["Beats", "Mean HR (bpm)", "Poincaré SD1 (ms)", "LF/HF"]
    df, xc, rn = specs["RR After"]
    assert xc == "Time in segment (s)" and df["Time in segment (s)"].iloc[0] == 0.0
    df, xc, _rn = specs["Poincaré Before"]
    assert xc == "RR_n (ms)"
    assert specs["HR block means (bpm)"][1] == 0


def test_main_prism_export_includes_the_comparison(tmp_path):
    pytest.importorskip("pzfx")
    from ecg.core.analysis import analyse_core
    from ecg.io.export import PrismExporter
    rng = np.random.default_rng(0)
    rr = 120 + 2 * rng.standard_normal(600)
    rp = (np.r_[0, np.cumsum(np.round(rr))] + 500).astype(int)
    sig = np.zeros(rp[-1] + 1000)
    results = analyse_core(sig, rp, FS)
    without = PrismExporter.build_and_write(tmp_path / "a.pzfx", results, subject="M1")
    with_cmp = PrismExporter.build_and_write(tmp_path / "b.pzfx", results, subject="M1",
                                             comparison=_result())
    assert with_cmp == without + len(se.prism_tables(_result()))


def test_a_label_named_like_an_export_column_falls_back_to_letters():
    res = _result(2, labels=("Metric", "After"))
    df = se.comparison_frame(res)
    assert list(df.columns)[:3] == ["Metric", "A", "B"]
    assert df["Metric"].iloc[0] == "Beats"
    se.prism_tables(res)                                      # no ValueError


def test_csv_opens_in_excel_with_its_symbols(tmp_path):
    path = tmp_path / "cmp.csv"
    se.write_csv(_result(), str(path))
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and "Δ%".encode() in raw


def test_main_exports_take_a_comparison_only_while_its_basis_is_current():
    from types import SimpleNamespace
    from ecg.ui.compare_segments import CompareSegmentsMixin
    res = _result()
    sig = {"now": ("peaks", 1)}
    app = SimpleNamespace(analysis=SimpleNamespace(last_comparison=res,
                                                   last_comparison_basis=("peaks", 1)),
                          _compare_signature=lambda: sig["now"],
                          _get_freq_bands=lambda: (None, res.lf_band, res.hf_band))
    assert CompareSegmentsMixin._current_comparison(app) is res
    app._get_freq_bands = lambda: (None, (0.15, 1.5), (1.5, 5.0))     # another LF band since
    assert CompareSegmentsMixin._current_comparison(app) is None
    app._get_freq_bands = lambda: (None, res.lf_band, res.hf_band)
    sig["now"] = ("peaks", 2)                                  # peaks edited since
    assert CompareSegmentsMixin._current_comparison(app) is None
    app.analysis.last_comparison_basis = None
    sig["now"] = None
    assert CompareSegmentsMixin._current_comparison(app) is None


def test_main_exports_leave_out_a_comparison_run_before_the_intervals():
    """Intervals measured after the run: it lacks their PR / QRS, so the
    main exports wait for it to be run again."""
    from types import SimpleNamespace
    from ecg.ui.compare_segments import CompareSegmentsMixin
    res, old_ivl, new_ivl = _result(), object(), object()
    analysis = SimpleNamespace(last_comparison=res, last_comparison_basis=("peaks", 1),
                               last_comparison_intervals=old_ivl,
                               results={"intervals": old_ivl})
    app = SimpleNamespace(analysis=analysis, _compare_signature=lambda: ("peaks", 1),
                          _get_freq_bands=lambda: (None, res.lf_band, res.hf_band))
    assert CompareSegmentsMixin._current_comparison(app) is res
    analysis.results["intervals"] = new_ivl                    # measured again
    assert CompareSegmentsMixin._current_comparison(app) is None
    analysis.last_comparison_intervals = new_ivl               # compared again
    assert CompareSegmentsMixin._current_comparison(app) is res


def test_main_delta_labels_are_the_table_labels():
    pytest.importorskip("tkinter")
    from ecg.experimental.breath_hr import COUPLING_METRICS
    from ecg.experimental.respiration import BREATH_METRICS
    from ecg.ui.compare_segments import CompareSegmentsMixin as M
    rows = (list(M._SEGMENT_TABLE_METRICS) + list(M._SEGMENT_INTERVAL_METRICS)
            + list(BREATH_METRICS) + list(COUPLING_METRICS))
    label = {k: lbl for k, lbl, _u in rows}
    assert tuple(label[k] for k in se.MAIN_DELTA_KEYS) == se.MAIN_DELTA_LABELS


def test_coupling_and_respiratory_hf_reach_every_prism_table():
    """The coupling and the HF power at the breathing rate: a Prism table
    each, a Δ % table for those a % makes sense of, titled as the Group tab
    titles them (one template for both)."""
    from ecg.experimental.breath_hr import COUPLING_METRICS
    from ecg.io.group_compare import pct_table_title
    from ecg.io.prism_template import recording_tables
    res = _result()
    five = ("rsa_plv", "rsa_plv_amp", "rsa_plv_phase", "br_hf_ms2", "br_hf_ratio")
    rows = [m for m in COUPLING_METRICS if m[0] in five]
    res.metrics = list(res.metrics) + rows
    for k, seg in enumerate(res.segs):
        seg.update({key: 0.5 * (k + 1) for key in five})
    tables = {t[0]: t[1] for t in recording_tables(res)}
    titles = {key: f"{label} ({unit})" if unit else label for key, label, unit in rows}
    for key in five:
        assert tables[titles[key]].iloc[0, 0] == 0.5
        in_delta = key in se.MAIN_DELTA_KEYS
        assert (pct_table_title(titles[key]) in tables) is in_delta
        assert in_delta is (key in ("rsa_plv", "rsa_plv_amp", "br_hf_ms2"))
    assert tables["Δ % Breath–HR coupling"].iloc[0, 0] == pytest.approx(100.0)
