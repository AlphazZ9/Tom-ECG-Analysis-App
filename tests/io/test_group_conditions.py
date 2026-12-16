"""Group tab, By Condition: one animal recorded once per condition (two
drugs), the recordings paired by animal across the conditions; the
condition × segment RM ANOVA; the Prism tables; conditions guessed from the
file names."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ecg.io import group_compare as gc
from ecg.io import group_conditions as gcond
from ecg.io import group_data as gd
from ecg.io.prism_template import read_tables, write_metric_pzfx

HR = "Mean HR (60000/mean NN) (bpm)"
WHOLE_HR = "Mean HR (60000/mean NN) (bpm)"
LABELS = ["Pre Stim", "Stim", "Post Stim"]


def _table(path, n=6, conditions=("DMX", "NA"), set_conditions=True):
    """*n* mice, each recorded once per condition ('<i> - STIM OPTO <cond>.smr'):
    under DMX the stimulation lowers HR by 40 bpm, under NA by 10."""
    from ecg.io.group_table import group_row
    metrics = [("hr_mean", "Mean HR (60000/mean NN)", "bpm"), ("sdnn", "SDNN", "ms")]
    rng = np.random.default_rng(5)
    for i in range(n):
        for c in conditions:
            drop = 40.0 if c == "DMX" else 10.0
            base = 520.0 + 6 * i + (5 if c == "NA" else 0)
            hr = [base, base - drop + rng.normal(0, 2), base + rng.normal(0, 2)]
            segs = [{"label": lbl, "t_lo": 600.0 + 120 * k, "t_hi": 660.0 + 120 * k,
                     "duration_s": 60.0, "hr_mean": hr[k], "sdnn": 4.0 + 0.3 * k + 0.1 * i}
                    for k, lbl in enumerate(LABELS)]
            fname = f"{i + 1} - STIM OPTO {c}.smr"
            row = group_row(str(i + 1), fname, segs, metrics)
            for k in ("subject", "file"):
                row.pop(k, None)
            lines = {gd.SHEET_SEGMENTS: pd.DataFrame([row]),
                     gd.SHEET_WHOLE: pd.DataFrame([{WHOLE_HR: base - 5 + rng.normal(0, 1)}])}
            gd.add_recording(str(path), str(i + 1), "M", fname, lines)
    sh = gd.read_sheets(str(path))
    an = gd.animals_frame(sh)
    if set_conditions:
        an["condition"] = [f.rsplit(" ", 1)[1][:-4] for f in an["file"]]
        gd.save_animals(str(path), an)
        sh = gd.read_sheets(str(path))
        an = gd.animals_frame(sh)
    return sh, an


def test_the_condition_is_kept_in_the_animals_sheet(tmp_path):
    p = tmp_path / "g.xlsx"
    sh, an = _table(p, n=2)
    assert list(an["condition"]) == ["DMX", "NA", "DMX", "NA"]
    # Adding a recording again keeps its condition, as its group.
    gd.add_recording(str(p), "1", "M", "1 - STIM OPTO DMX.smr",
                     {gd.SHEET_WHOLE: pd.DataFrame([{WHOLE_HR: 500.0}])})
    an = gd.animals_frame(gd.read_sheets(str(p)))
    assert an.set_index("file").loc["1 - STIM OPTO DMX.smr", "condition"] == "DMX"


def test_conditions_are_guessed_from_the_file_names(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx", n=2, set_conditions=False)
    guess = gcond.guess_conditions(an)
    assert guess[("1", "1 - STIM OPTO DMX.smr")] == "DMX"
    assert guess[("2", "2 - STIM OPTO NA.smr")] == "NA"
    # A condition already typed is kept; a subject recorded once gets none.
    an.loc[0, "condition"] = "Dexmedetomidine"
    assert ("1", "1 - STIM OPTO DMX.smr") not in gcond.guess_conditions(an)
    one = an.iloc[[0]]
    assert gcond.guess_conditions(one) == {}


def test_condition_map_pairs_by_subject_and_says_who_is_left_out():
    an = pd.DataFrame([
        {"subject": "1", "file": "a", "condition": "DMX", "use": True},
        {"subject": "1", "file": "b", "condition": "NA", "use": True},
        {"subject": "2", "file": "c", "condition": "DMX", "use": True},      # alone
        {"subject": "3", "file": "d", "condition": "", "use": True},         # none
        {"subject": "4", "file": "e", "condition": "DMX", "use": True},
        {"subject": "4", "file": "f", "condition": "DMX", "use": True},      # twice
        {"subject": "4", "file": "g", "condition": "NA", "use": True}])
    cmap, order, notes = gcond.condition_map(an)
    assert cmap == {("1", "a"): ("1", "DMX"), ("1", "b"): ("1", "NA")}
    assert order == ["DMX", "NA"]
    text = " ".join(notes)
    assert "3 (d)" in text and "2 (DMX)" in text and "4 DMX (e, f)" in text


def test_rm_anova_within_matches_the_one_way_and_known_values():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(8, 4)) + np.arange(4)
    one = gcond.rm_anova_within(y[:, :, None], ("A", "B"))
    ref = gc.mixed_anova(y, ["g"] * 8).iloc[0]
    assert list(one["Source"]) == ["A"]
    for col in ("F", "p", "epsilon", "p GG"):
        assert one[col].iloc[0] == pytest.approx(ref[col])
    # Two levels × two levels: each effect is a paired t on its contrast (F = t²).
    y2 = rng.normal(size=(7, 2, 2))
    an = gcond.rm_anova_within(y2, ("Cond", "Seg")).set_index("Source")
    inter = (y2[:, 1, 1] - y2[:, 1, 0]) - (y2[:, 0, 1] - y2[:, 0, 0])
    t = stats.ttest_1samp(inter, 0.0)
    assert an.loc["Cond × Seg", "F"] == pytest.approx(t.statistic ** 2)
    assert an.loc["Cond × Seg", "p"] == pytest.approx(t.pvalue)
    assert an.loc["Cond", "epsilon"] == 1.0


def test_whole_recording_by_condition_is_paired(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gcond.analyse_whole_by_condition(sh, an)
    assert res.groups == ["DMX", "NA"] and res.by == gcond.BY_CONDITION
    r = res.stats.set_index("Metric").loc[WHOLE_HR]
    assert r["test"] == "paired Wilcoxon" and r["n paired"] == 6
    assert r["p"] == pytest.approx(2 / 64)          # NA higher in every mouse
    titles = [t[0] for t in res.prism]
    tb = dict(res.prism)[f"{WHOLE_HR} · by condition"]
    assert f"{WHOLE_HR} · by condition" in titles
    assert list(tb.columns) == ["DMX", "NA"] and list(tb.index) == [str(i) for i in range(1, 7)]


def test_segments_by_condition(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gc_res = gcond.analyse_segments_by_condition(sh, an, "Pre Stim",
                                                       pairs=gc.PAIRS_REF)
    assert gc_res.groups == ["DMX", "NA"]
    r = res.stats.set_index("Metric").loc[HR]
    assert r["DMX Δ Stim mean"] == pytest.approx(-40, abs=2)
    assert r["NA Δ Stim mean"] == pytest.approx(-10, abs=2)
    assert r["Stim conditions test"] == "paired Wilcoxon"
    assert r["Stim conditions p"] == pytest.approx(2 / 64)
    assert r["n every condition and segment"] == 6
    assert math.isfinite(r["condition × segment p GG"])
    assert "Condition × Segment" in set(res.anova["Source"])
    # One row per mouse, the two recordings never counted as two animals.
    assert len(res.per_animal) == 6
    assert f"{HR} · DMX · Stim" in res.per_animal.columns
    assert f"Δ {HR} · NA · Post Stim" in res.per_animal.columns
    titles = dict(res.prism)
    assert list(titles[f"{HR} · DMX"].columns) == LABELS
    assert list(titles[f"{HR} · Stim · by condition"].columns) == ["DMX", "NA"]
    assert list(titles[f"Δ {HR} (Stim − Pre Stim) · by condition"].columns) == ["DMX", "NA"]
    assert any("condition × segment" in t for t in res.display["Test"])


def test_one_pair_percent_and_all_pairs_refused(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx")
    res = gcond.analyse_segments_by_condition(sh, an, "Pre Stim", "Stim", pct=True)
    r = res.stats.set_index("Metric").loc[HR]
    assert r["DMX Δ Stim mean"] == pytest.approx(-40 / 530 * 100, abs=1)
    assert f"{gc.pct_name(HR, 'Pre Stim')} (Stim) · by condition" in dict(res.prism)
    with pytest.raises(ValueError, match="One pair or All vs reference"):
        gcond.analyse_segments_by_condition(sh, an, "Pre Stim", pairs=gc.PAIRS_ALL)


def test_no_condition_says_what_to_do(tmp_path):
    sh, an = _table(tmp_path / "g.xlsx", n=2, set_conditions=False)
    with pytest.raises(ValueError, match="Condition"):
        gcond.analyse_whole_by_condition(sh, an)


def test_exports_and_figure(tmp_path):
    from matplotlib.figure import Figure
    from ecg.ui.group_tab_figure import draw_group_tab_figure
    sh, an = _table(tmp_path / "g.xlsx")
    for res in (gcond.analyse_segments_by_condition(sh, an, "Pre Stim", pairs=gc.PAIRS_REF,
                                                    metrics="all"),
                gcond.analyse_whole_by_condition(sh, an, metrics="all")):
        gc.write_results(str(tmp_path / "s.xlsx"), res, "g.xlsx")
        pz = tmp_path / "r.pzfx"
        write_metric_pzfx(res.prism, str(pz))
        assert len(read_tables(str(pz))) == len(res.prism)
        fig = Figure()
        assert draw_group_tab_figure(fig, res, metric=res.figure["metric"]) is True


def test_grouped_prism_table_by_condition(tmp_path):
    """Conditions × segments: each mouse the same subcolumn in every
    condition (Prism: repeated measures by both factors)."""
    sh, an = _table(tmp_path / "g.xlsx", n=4)
    res = gcond.analyse_segments_by_condition(sh, an, "Pre Stim", pairs=gc.PAIRS_REF, pct=True)
    pz = tmp_path / "r.pzfx"
    write_metric_pzfx(res.prism, str(pz))
    tables = read_tables(str(pz))
    tb = tables[f"{HR} · by condition{gc.GROUPED}"]
    assert tb["type"] == "TwoWay" and tb["rows"] == LABELS
    assert list(tb["subcolumns"]) == ["DMX", "NA"]
    assert tb["subcolumn_titles"] == ["1", "2", "3", "4"] * 2
    df = sh[gd.SHEET_SEGMENTS]
    na2 = df.loc[df["file"] == "2 - STIM OPTO NA.smr", f"{HR} Stim"].iloc[0]
    assert float(tb["subcolumns"]["NA"][1][1]) == pytest.approx(na2)
    pct = tables[f"{gc.pct_name(HR, 'Pre Stim')} · by condition{gc.GROUPED}"]
    assert pct["rows"] == ["Stim", "Post Stim"]
