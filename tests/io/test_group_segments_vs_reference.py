"""Group tab, Pre/Post segments, "All vs reference": every segment of the
table against one reference (Pre / Stim / Post: Stim vs Pre and Post vs
Pre), the Friedman / RM ANOVA over all of them, the Δ % option, the Prism
tables and the multi-segment figure."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from ecg.core.metric_families import is_descriptive
from ecg.io import group_compare as gc
from ecg.io import group_data as gd
from ecg.io.prism_template import read_tables, write_metric_pzfx
from ecg.io.segment_export import COURSE_SUFFIX

HR = "Mean HR (60000/mean NN) (bpm)"
SDNN = "SDNN (ms)"
LABELS = ["Pre Stim", "Stim", "Post Stim"]


def _table(path, n=8, flag=None, drop=None):
    """*n* animals with Pre Stim / Stim / Post Stim; Control: HR −40 bpm
    under the stimulation, back after; CNO: −10. *flag* (animal index) has a
    quality alert on Stim; *drop* (animal index) has no Post Stim."""
    from ecg.io.group_table import append_group_row, group_row
    metrics = [("hr_mean", "Mean HR (60000/mean NN)", "bpm"), ("sdnn", "SDNN", "ms"),
               ("sd1", "Poincaré SD1", "ms"), ("sd2", "Poincaré SD2", "ms")]
    rng = np.random.default_rng(3)
    groups = {}
    for i in range(n):
        grp = "Control" if i % 2 == 0 else "CNO"
        groups[f"M{i + 1}"] = grp
        drop_hr = 40.0 if grp == "Control" else 10.0
        base = 520.0 + 5 * i
        hr = [base, base - drop_hr + rng.normal(0, 2), base + rng.normal(0, 2)]
        labels = LABELS[:2] if drop == i else LABELS
        segs = [{"label": lbl, "t_lo": 600.0 + 120 * k, "t_hi": 660.0 + 120 * k,
                 "duration_s": 60.0, "hr_mean": hr[k], "sdnn": 4.0 + 0.5 * k + 0.1 * i,
                 "sd1": 2.0 + 0.1 * k, "sd2": 6.0 + 0.1 * i}
                for k, lbl in enumerate(labels)]
        flags = [[] for _ in labels]
        if flag == i:
            flags[1] = ["few beats"]
        append_group_row(str(path), group_row(f"M{i + 1}", f"M{i + 1}.smr", segs, metrics,
                                              flags=flags))
    sh = gd.read_sheets(str(path))
    an = gd.animals_frame(sh)
    an["group"] = an["subject"].map(groups)
    return sh, an


def test_every_segment_is_compared_with_the_reference(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gc.analyse_segments(sh, an, gc.BY_NONE, "Pre Stim", "", pairs=gc.PAIRS_REF)
    tests = list(res.display["Test"])
    assert f"{HR}: Pre Stim → Stim → Post Stim" in tests
    # Post Stim is tested too (All pairs left it without a partner).
    assert "    Stim − Pre Stim" in tests and "    Post Stim − Pre Stim" in tests
    r = res.stats.set_index("Metric").loc[HR]
    g = gc.ALL_LABEL
    assert r[f"{g} n complete"] == 8
    assert r[f"{g} Δ Stim mean"] == pytest.approx(-25, abs=2)
    assert r[f"{g} Δ Post Stim mean"] == pytest.approx(0, abs=2)
    assert r[f"{g} Stim vs Pre Stim Wilcoxon p"] == pytest.approx(2 / 256)
    # Holm over the two comparisons: the smaller p doubled.
    assert r[f"{g} Stim vs Pre Stim Wilcoxon p (Holm, comparisons)"] == pytest.approx(
        min(1.0, 2 * r[f"{g} Stim vs Pre Stim Wilcoxon p"]))


def test_friedman_and_rm_anova_match_scipy_and_mixed_anova(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gc.analyse_segments(sh, an, gc.BY_NONE, "Pre Stim", "", pairs=gc.PAIRS_REF)
    df = sh[gd.SHEET_SEGMENTS]
    y = np.column_stack([df[f"{HR} {t}"].astype(float) for t in LABELS])
    r = res.stats.set_index("Metric").loc[HR]
    g = gc.ALL_LABEL
    assert r[f"{g} Friedman p"] == pytest.approx(stats.friedmanchisquare(*y.T).pvalue)
    an1 = gc.mixed_anova(y, [g] * len(y))
    assert r[f"{g} RM ANOVA p GG"] == pytest.approx(float(an1["p GG"].iloc[0]))
    assert "Segment" in set(res.anova["Source"])
    # Holm over the metrics on the Friedman p.
    assert f"{g} Friedman p (Holm)" in res.stats.columns


def test_groups_get_the_change_compared_and_the_mixed_anova(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gc.analyse_segments(sh, an, gc.BY_GROUP, "Pre Stim", "", pairs=gc.PAIRS_REF)
    assert res.groups == ["Control", "CNO"]
    r = res.stats.set_index("Metric").loc[HR]
    assert r["Control Δ Stim mean"] == pytest.approx(-40, abs=2)
    assert r["CNO Δ Stim mean"] == pytest.approx(-10, abs=2)
    assert r["Stim between test"] == "Mann-Whitney"
    assert r["Stim between p"] == pytest.approx(0.0286, abs=1e-3)     # 4 vs 4, all apart
    assert math.isfinite(r["group × segment p GG"])
    assert "Group × segment" in set(res.anova["Source"])
    assert any("group × segment" in t for t in res.display["Test"])
    # Prism: per group one table with the three segments (a one-way RM ANOVA
    # or Friedman in Prism), and the change of each segment by group.
    titles = [t[0] for t in res.prism]
    assert f"{HR} · Control" in titles and f"{HR} · CNO" in titles
    tb = dict((t[0], t[1]) for t in res.prism)[f"{HR} · Control"]
    assert list(tb.columns) == LABELS and len(tb) == 4
    assert f"Δ {HR} (Stim − Pre Stim)" in titles


def test_percent_change_of_the_reference(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gc.analyse_segments(sh, an, gc.BY_GROUP, "Pre Stim", "", pairs=gc.PAIRS_REF,
                              pct=True)
    r = res.stats.set_index("Metric").loc[HR]
    df = sh[gd.SHEET_SEGMENTS].set_index("subject")
    ctrl = [s for s in df.index if int(s[1:]) % 2 == 1]
    pct_ctrl = [100 * (df.loc[s, f"{HR} Stim"] - df.loc[s, f"{HR} Pre Stim"])
                / df.loc[s, f"{HR} Pre Stim"] for s in ctrl]
    assert r["Control Δ Stim mean"] == pytest.approx(np.mean(pct_ctrl))
    # The Friedman stays on the values (the % keeps each animal's order).
    raw = gc.analyse_segments(sh, an, gc.BY_GROUP, "Pre Stim", "", pairs=gc.PAIRS_REF)
    assert r["Control Friedman p"] == pytest.approx(
        raw.stats.set_index("Metric").loc[HR, "Control Friedman p"])
    assert any("Δ % Stim vs Pre Stim" in t for t in res.display["Test"])
    assert any(n.startswith("Δ % of Pre Stim") for n in res.notes)
    titles = [t[0] for t in res.prism]
    name = gc.pct_name(HR, "Pre Stim")
    assert name == "Mean HR (60000/mean NN) (Δ % vs Pre Stim)"
    # Prism: the title Compare segments gives it, without the reference.
    assert gc.pct_table_title(HR) == "Δ % Mean HR (60000/mean NN)"
    pct = gc.pct_table_title(HR)
    assert f"{pct} · Control" in titles and f"{pct} (Stim)" in titles
    # Along all the segments, the reference first at 0 %: the Pre / Stim /
    # Post graph of the template, an animal per row.
    course = dict((t[0], t[1]) for t in res.prism)[f"{pct}{COURSE_SUFFIX} · Control"]
    assert list(course.columns) == LABELS and len(course) == len(ctrl)
    assert list(course["Pre Stim"]) == [0.0] * len(ctrl)
    assert list(course["Stim"]) == pytest.approx(pct_ctrl)
    # The figure starts every animal at 0 %.
    fig_v = res.figure["values"][HR]
    assert all(v[0] == 0.0 for v in fig_v.values())


def test_a_row_to_check_and_a_missing_segment(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx", flag=2, drop=4)
    res = gc.analyse_segments(sh, an, gc.BY_NONE, "Pre Stim", "", pairs=gc.PAIRS_REF)
    assert any(n.startswith("Left out") and "M3" in n for n in res.notes)
    # M5 has no Post Stim: out of the Friedman, in Stim vs Pre Stim.
    assert any("M5" in n and "Friedman" in n for n in res.notes)
    r = res.stats.set_index("Metric").loc[HR]
    g = gc.ALL_LABEL
    assert r[f"{g} n complete"] == 6
    assert r[f"{g} Stim vs Pre Stim n pairs"] == 7
    assert r[f"{g} Post Stim vs Pre Stim n pairs"] == 6
    kept = gc.analyse_segments(sh, an, gc.BY_NONE, "Pre Stim", "", pairs=gc.PAIRS_REF,
                               leave_out=False)
    assert kept.stats.set_index("Metric").loc[HR, f"{g} n complete"] == 7


def test_two_segments_and_errors(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gc.analyse_segments(sh, an, gc.BY_NONE, "Stim", "", pairs=gc.PAIRS_REF)
    assert "    Pre Stim − Stim" in list(res.display["Test"])
    with pytest.raises(ValueError):
        gc.analyse_segments(sh, an, gc.BY_NONE, "", "", pairs=gc.PAIRS_REF)


def test_exports_and_figure(tmp_path):
    from matplotlib.figure import Figure
    from ecg.ui.group_tab_figure import draw_group_tab_figure
    sh, an = _table(tmp_path / "g.xlsx")
    for pct in (False, True):
        res = gc.analyse_segments(sh, an, gc.BY_GROUP, "Pre Stim", "", pairs=gc.PAIRS_REF,
                                  metrics="all", pct=pct)
        out = tmp_path / f"r{pct}.xlsx"
        gc.write_results(str(out), res, "g.xlsx")
        assert out.exists()
        pz = tmp_path / f"r{pct}.pzfx"
        write_metric_pzfx(res.prism, str(pz))
        assert len(read_tables(str(pz))) == len(res.prism)
        for metric in (HR, SDNN):
            fig = Figure()
            assert draw_group_tab_figure(fig, res, metric=metric, show_animals=True) is True
            assert len(fig.axes) == 2           # one panel per group
            ax = fig.axes[0]
            assert [t.get_text() for t in ax.get_xticklabels()] == LABELS


def test_percent_leaves_out_a_reference_not_above_0_and_keeps_data_rows_raw(tmp_path):
    """A reference of 0: no Δ % for that animal, in the tests and the figure
    (no orphan 0 % point); the Data analysed rows keep their change in their
    own unit."""
    sh, an = _table(tmp_path / "g.xlsx")
    df = sh[gd.SHEET_SEGMENTS]
    df.loc[0, f"{HR} Pre Stim"] = 0.0
    for k, t in enumerate(LABELS):                     # a Data analysed row
        df[f"Beats (n) {t}"] = [500.0 + 10 * k + i for i in range(len(df))]
    assert is_descriptive("Beats (n)")
    res = gc.analyse_segments(sh, an, gc.BY_NONE, "Pre Stim", "", pairs=gc.PAIRS_REF,
                              metrics="all", pct=True)
    g = gc.ALL_LABEL
    r = res.stats.set_index("Metric")
    assert r.loc[HR, f"{g} Δ Stim n"] == 7
    assert "M1" not in {k[0] for k in res.figure["values"][HR]}
    assert any(n.startswith("No Δ % where Pre Stim") for n in res.notes)
    data_rows = [m for m in r.index if not r.loc[m, "Tested"]]
    assert data_rows
    for m in data_rows:
        raw = [df.loc[i, f"{m} Stim"] - df.loc[i, f"{m} Pre Stim"] for i in range(len(df))]
        assert r.loc[m, f"{g} Δ Stim mean"] == pytest.approx(np.nanmean(raw))


def test_grouped_prism_tables_groups_by_segments(tmp_path):
    """Prism Grouped table per metric: rows the segments, a data set per
    group, a subcolumn per animal (titled), the smaller group padded with
    blank subcolumns; Δ % too, without the reference row."""
    from ecg.io.prism_template import grouped_notes
    sh, an = _table(tmp_path / "g.xlsx", n=7, drop=3)
    res = gc.analyse_segments(sh, an, gc.BY_GROUP, "Pre Stim", "", pairs=gc.PAIRS_REF,
                              pct=True)
    pz = tmp_path / "r.pzfx"
    write_metric_pzfx(res.prism, str(pz), notes=grouped_notes(res.prism))
    tables = read_tables(str(pz))
    tb = tables[f"{HR}{gc.GROUPED}"]
    assert tb["type"] == "TwoWay"
    assert tb["rows"] == LABELS
    assert list(tb["subcolumns"]) == ["Control", "CNO"]
    # Control: M1 M3 M5 M7; CNO: M2 M4 M6 and one blank subcolumn.
    assert tb["subcolumn_titles"] == ["M1", "M3", "M5", "M7", "M2", "M4", "M6", None]
    cno = tb["subcolumns"]["CNO"]
    assert len(cno) == 4 and cno[3] == [None, None, None]
    df = sh[gd.SHEET_SEGMENTS].set_index("subject")
    assert float(cno[0][1]) == pytest.approx(df.loc["M2", f"{HR} Stim"])
    assert cno[1][2] is None                     # M4 has no Post Stim
    pct = tables[f"{gc.pct_table_title(HR)}{gc.GROUPED}"]
    assert pct["rows"] == ["Stim", "Post Stim"]
    m1 = pct["subcolumns"]["Control"][0]
    assert float(m1[0]) == pytest.approx(
        100 * (df.loc["M1", f"{HR} Stim"] / df.loc["M1", f"{HR} Pre Stim"] - 1))
    # Beats, duration: described, not tested, so no Grouped table.
    assert not any(is_descriptive(t[0].split(" · ")[0]) for t in res.prism
                   if t[0].endswith(gc.GROUPED))
    # One group: nothing to put side by side.
    one = gc.analyse_segments(sh, an, gc.BY_NONE, "Pre Stim", "", pairs=gc.PAIRS_REF)
    assert not any(t[0].endswith(gc.GROUPED) for t in one.prism)
    assert grouped_notes(one.prism) == []


def test_grouped_prism_tables_one_pair(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gc.analyse_segments(sh, an, gc.BY_GROUP, "Pre Stim", "Stim")
    tb = dict(res.prism)[f"{HR}{gc.GROUPED}"]
    assert list(tb.index) == ["Pre Stim", "Stim"]
    assert list(dict.fromkeys(tb.columns.get_level_values(0))) == ["Control", "CNO"]


def test_grouped_template_refill_grows_and_keeps_replicates(tmp_path):
    """A template whose Grouped table had fewer animals gets more
    subcolumns; one with more keeps them, emptied."""
    from ecg.io.prism_template import fill_template
    small, an_s = _table(tmp_path / "s.xlsx", n=4)
    big, an_b = _table(tmp_path / "b.xlsx", n=10)
    r_small = gc.analyse_segments(small, an_s, gc.BY_GROUP, "Pre Stim", "", pairs=gc.PAIRS_REF)
    r_big = gc.analyse_segments(big, an_b, gc.BY_GROUP, "Pre Stim", "", pairs=gc.PAIRS_REF)
    tpl = tmp_path / "tpl.pzfx"
    write_metric_pzfx(r_small.prism, str(tpl))
    out = tmp_path / "out.pzfx"
    report = fill_template(str(tpl), r_big.prism, str(out))
    assert not report.appended
    tb = read_tables(str(out))[f"{HR}{gc.GROUPED}"]
    assert [len(v) for v in tb["subcolumns"].values()] == [5, 5]
    assert len(tb["subcolumn_titles"]) == 10 and None not in tb["subcolumn_titles"]
    text = out.read_text(encoding="utf-8")
    assert 'Replicates="5" TableType="TwoWay"' in text
    back = tmp_path / "back.pzfx"
    fill_template(str(out), r_small.prism, str(back))
    tb = read_tables(str(back))[f"{HR}{gc.GROUPED}"]
    assert [len(v) for v in tb["subcolumns"].values()] == [5, 5]
    assert tb["subcolumn_titles"] == ["M1", "M3", None, None, None,
                                      "M2", "M4", None, None, None]
    assert tb["subcolumns"]["Control"][2] == [None, None, None]
