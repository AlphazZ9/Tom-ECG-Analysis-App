"""Group tab: opens a group table, lists the animals (group and use saved in
the table), runs the chosen analysis at once and enables its exports; Add
open recording writes the recording open (whole, time course, annotations,
events, segments) to the table."""
from __future__ import annotations

import os
import tkinter as tk
from types import SimpleNamespace as NS

import numpy as np
import pytest

import customtkinter as ctk  # type: ignore[import-untyped]
from ecg.ui.widgets import PillGroup

from ecg.io import db
from ecg.io import group_compare as gc
from ecg.io import group_conditions as gcond
from ecg.io import group_data as gd
from ecg.ui import tab_group as tg
from ecg.ui.tab_group import TabGroupMixin, recording_lines
from tests.io.test_group_compare import _table


@pytest.fixture
def root(monkeypatch, tmp_path):
    errors: "list" = []
    monkeypatch.setattr(tg.messagebox, "showerror", lambda *a, **k: errors.append(a))
    try:
        r = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    r.withdraw()
    r.errors = errors
    yield r
    for after_id in r.tk.splitlist(r.tk.call("after", "info")):
        r.tk.call("after", "cancel", after_id)
    r.destroy()


def _walk(w):
    yield w
    for c in w.winfo_children():
        yield from _walk(c)


def _results_text(frame) -> str:
    return next(w for w in _walk(frame) if isinstance(w, tk.Text)).get("1.0", "end")


def _button(frame, text):
    return next(w for w in _walk(frame) if isinstance(w, ctk.CTkButton)
                and w.cget("text") == text)


def _page(root, state):
    app = NS(_bind_hover_tip=lambda *a, **k: None, _grouptab_state=state)
    frame = ctk.CTkFrame(root)
    frame.pack(fill="both", expand=True)
    TabGroupMixin._build_group_page(app, frame)
    frame.update()
    return app, frame


@pytest.mark.parametrize("analysis, expect", [
    (gc.AN_TIME, "RM ANOVA Group × time"),
    (gc.AN_SEGMENTS, "Δ Mean HR (bpm) (Post − Pre)"),
    (gc.AN_WHOLE, "Mean HR (60000/mean NN) (bpm)"),
    (gc.AN_EVENTS, "Δ rCSI (post − pre)"),
])
def test_each_analysis_runs_on_open(root, tmp_path, analysis, expect):
    p = _table(tmp_path)
    _app, frame = _page(root, {"path": p, "analysis": analysis, "by": gc.BY_GROUP,
                               "stim": "Stim", "from": "-4", "to": "8", "w0": "0", "w1": "2"})
    text = _results_text(frame)
    assert expect in text and "Control" in text and "CNO" in text, text
    assert _button(frame, "Figure…").cget("state") == "normal"
    assert not root.errors


def test_group_and_use_are_saved_in_the_table(root, tmp_path):
    p = _table(tmp_path, n=4)
    app, frame = _page(root, {"path": p, "analysis": gc.AN_WHOLE, "by": gc.BY_GROUP})
    combos = [w for w in _walk(frame) if isinstance(w, ctk.CTkComboBox)
              and w.cget("values") and "Control" in w.cget("values")]
    combos[0].set("Vehicle")
    combos[0]._command("Vehicle")
    checks = [w for w in _walk(frame) if isinstance(w, ctk.CTkCheckBox) and w.cget("text") == ""]
    checks[1].deselect()
    checks[1]._command()
    an = gd.animals_frame(gd.read_sheets(p))
    assert an.iloc[0]["group"] == "Vehicle" and not an.iloc[1]["use"]
    assert "Vehicle" in _results_text(frame)


def test_no_table_no_result(root, tmp_path):
    _app, frame = _page(root, {"path": str(tmp_path / "missing.xlsx")})
    assert _button(frame, "Figure…").cget("state") == "disabled"


def test_a_time_course_without_annotation_says_why(root, tmp_path):
    p = _table(tmp_path, n=4)
    sh = gd.read_sheets(p)
    del sh[gd.SHEET_ANNOT]
    gd.write_sheets(p, sh)
    _app, frame = _page(root, {"path": p, "analysis": gc.AN_TIME})
    assert "annotation" in _results_text(frame)


def _open_recording(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    rr = 120 + rng.normal(0, 2, 3000)
    t = np.cumsum(rr) / 1000
    results = {"rr_ms": rr, "rr_t_s": t, "rr_valid": np.ones(len(rr), bool), "hr": {}}
    rows = [NS(label="Mean HR (60000/mean NN)", unit="bpm", value=500.0)]
    monkeypatch.setattr(db, "list_event_rows", lambda **k: [
        {"label": "Stim", "onset_s": 100.0, "valid": True,
         "metrics": {"rCSI": {"pre": 1.0, "post": 2.0, "delta": 1.0}}}])
    app = NS(signal=NS(filepath=str(tmp_path / "Stim BNST - 1146 F.smr")),
             ent_subject=NS(get=lambda: "1146"), ent_sex=NS(get=lambda: "f"),
             analysis=NS(results=results, annotations=[{"t_start": 100.0, "label": "Stim"}]),
             export_ctrl=NS(metric_table=lambda: NS(rows=rows)),
             _current_comparison=lambda: None)
    app._group_lines_of_open_recording = (
        lambda comparison=None: TabGroupMixin._group_lines_of_open_recording(app, comparison))
    return app


def test_add_open_recording(tmp_path, monkeypatch):
    app = _open_recording(tmp_path, monkeypatch)
    p = str(tmp_path / "g.xlsx")
    n, replaced, what = TabGroupMixin._add_open_recording_to_group_table(app, p)
    assert (n, replaced) == (1, False)
    assert what == "1146: whole recording, time course, events, annotations"
    sh = gd.read_sheets(p)
    an = gd.animals_frame(sh)
    assert an.iloc[0]["sex"] == "F" and an.iloc[0]["file"] == "Stim BNST - 1146 F.smr"
    assert sh[gd.SHEET_WHOLE].iloc[0]["Mean HR (60000/mean NN) (bpm)"] == 500.0
    assert sh[gd.SHEET_TIME]["n_rr"].sum() == 3000
    # Nothing computed: refused, nothing written.
    app.analysis.results = None
    app.analysis.annotations = []
    monkeypatch.setattr(db, "list_event_rows", lambda **k: [])
    with pytest.raises(ValueError):
        TabGroupMixin._add_open_recording_to_group_table(app, str(tmp_path / "h.xlsx"))
    assert not (tmp_path / "h.xlsx").exists()


def test_recording_lines_with_a_comparison():
    segs = [{"label": "Pre", "t_lo": 0.0, "t_hi": 60.0, "hr_mean": 500.0},
            {"label": "Post", "t_lo": 60.0, "t_hi": 120.0, "hr_mean": 520.0}]
    cmp_ = NS(subject="7", filepath="/x/7.smr", segs=segs, metrics=[("hr_mean", "Mean HR", "bpm")],
              template="", flags=[[], []])
    lines = recording_lines(None, [], [], [], cmp_, "M")
    seg = lines[gd.SHEET_SEGMENTS]
    assert "subject" not in seg.columns and seg.iloc[0]["Mean HR (bpm) Post"] == 520.0
    # Not computed this time: left out, so an earlier add's lines stay.
    assert gd.SHEET_TIME not in lines and gd.SHEET_WHOLE not in lines


def test_nothing_is_opened_by_itself(root, tmp_path):
    _table(tmp_path, n=4)
    app = NS(_bind_hover_tip=lambda *a, **k: None)          # a new session
    frame = ctk.CTkFrame(root)
    TabGroupMixin._build_group_page(app, frame)
    assert app._grouptab_state["path"] == ""
    assert _button(frame, "✕  Close").cget("state") == "disabled"


def test_an_animal_is_removed_and_the_table_closed(root, tmp_path, monkeypatch):
    p = _table(tmp_path, n=4)
    monkeypatch.setattr(tg.messagebox, "askyesno", lambda *a, **k: True)
    app, frame = _page(root, {"path": p, "analysis": gc.AN_WHOLE, "by": gc.BY_GROUP})
    before = gd.animals_frame(gd.read_sheets(p))
    first = (before.iloc[0]["subject"], before.iloc[0]["file"])
    rm = [w for w in _walk(frame) if isinstance(w, ctk.CTkButton) and w.cget("text") == "✕"]
    assert len(rm) == len(before)
    rm[0].invoke()
    sh = gd.read_sheets(p)
    after = gd.animals_frame(sh)
    assert len(after) == len(before) - 1
    assert first not in set(zip(after["subject"], after["file"]))
    for name in (gd.SHEET_WHOLE, gd.SHEET_TIME):
        assert first[0] not in set(sh[name]["subject"].astype(str))
    _button(frame, "✕  Close").invoke()
    assert app._grouptab_state["path"] == "" and os.path.exists(p)
    assert _button(frame, "Figure…").cget("state") == "disabled"


def test_the_comparison_subject_keys_the_row(tmp_path, monkeypatch):
    """Audit: Add to group table keyed the row on the Subject entry, not on the
    subject the comparison ran under: the same file came in twice."""
    app = _open_recording(tmp_path, monkeypatch)
    app.ent_subject = NS(get=lambda: "")
    segs = [{"label": "Pre", "t_lo": 0.0, "t_hi": 60.0, "hr_mean": 500.0}]
    cmp_ = NS(subject="243", filepath=app.signal.filepath, segs=segs,
              metrics=[("hr_mean", "Mean HR", "bpm")], template="", flags=[[]])
    p = str(tmp_path / "g.xlsx")
    TabGroupMixin._add_open_recording_to_group_table(app, p, comparison=cmp_)
    assert list(gd.animals_frame(gd.read_sheets(p))["subject"]) == ["243"]


def test_add_open_asks_where_when_the_remembered_table_did_not_open(root, tmp_path, monkeypatch):
    """Audit: a remembered table that no longer opens is not written to silently."""
    gone = tmp_path / "moved.xlsx"
    asked = []
    monkeypatch.setattr(tg.filedialog, "asksaveasfilename",
                        lambda *a, **k: asked.append(k) or "")
    app, frame = _page(root, {"path": str(gone)})
    app.signal = NS(raw=np.zeros(3), filtered=None, filepath="/data/243.smr")
    app._grouptab_on_open()
    app._add_open_recording_to_group_table = lambda *a, **k: pytest.fail("written")
    _button(frame, "Add open recording…").invoke()
    assert asked and not gone.exists()


def test_group_prism_leaves_out_the_rows_left_out_and_pairs(root, tmp_path, monkeypatch):
    """Moved from the Compare segments group card: Prism… writes the tables
    without the rows the analysis left out, one per pair and metric in All
    pairs (the titles of the former card, so its templates still fill)."""
    from ecg.io import prism_template as pt
    from ecg.ui import compare_segments as cs
    from tests.io.test_group_compare import SEG_HR, _segments_table
    monkeypatch.setattr(pt, "PREFS_PATH", tmp_path / "prism.json")
    menus = []
    monkeypatch.setattr(cs, "prism_menu", lambda parent, button, new, fill, **_k: menus.append(new))
    path = tmp_path / "g.xlsx"
    _segments_table(path)
    _app, frame = _page(root, {"path": str(path), "analysis": gc.AN_SEGMENTS,
                                "by": gc.BY_NONE, "pairs": gc.PAIRS_ALL})
    out = tmp_path / "pairs.pzfx"
    monkeypatch.setattr(tg.filedialog, "asksaveasfilename", lambda *a, **k: str(out))
    _button(frame, "Prism… (new file / template)").invoke()
    menus[-1]()
    got = pt.read_tables(str(out))
    t1, t2 = f"{SEG_HR} · Post 1 vs Pre 1", f"{SEG_HR} · Post 5 vs Pre 5"
    assert got[t1]["rows"] == ["M1", "M2", "M3", "M4"]
    assert got[t2]["rows"] == ["M1", "M2", "M4"]               # M3: Post 5 few beats
    assert list(got[t2]["columns"]) == ["Pre 5", "Post 5"]
    assert "few beats" in out.read_text(encoding="utf-8")       # in the project notes


def test_all_vs_reference_and_percent_in_the_tab(root, tmp_path, monkeypatch):
    """All vs reference: the reference list only (the second one off), the
    Δ % box on, every segment tested against the reference; Prism writes a
    table per group with every segment and the Δ % tables."""
    from ecg.io import prism_template as pt
    from ecg.ui import compare_segments as cs
    from tests.io.test_group_segments_vs_reference import HR, _table as _ref_table
    monkeypatch.setattr(pt, "PREFS_PATH", tmp_path / "prism.json")
    menus = []
    monkeypatch.setattr(cs, "prism_menu", lambda parent, button, new, fill, **_k: menus.append(new))
    path = tmp_path / "g.xlsx"
    sh, an = _ref_table(path)
    gd.save_animals(str(path), an)
    _app, frame = _page(root, {"path": str(path), "analysis": gc.AN_SEGMENTS,
                                "by": gc.BY_GROUP, "pairs": gc.PAIRS_REF, "a": "Pre Stim",
                                "pct": True})
    text = _results_text(frame)
    assert "Pre Stim → Stim → Post Stim" in text, text
    assert "Δ % Post Stim vs Pre Stim" in text and "group × segment" in text
    combos = [w for w in _walk(frame) if isinstance(w, ctk.CTkComboBox)]
    ref_box = next(c for c in combos if c.get() == "Pre Stim")
    assert ref_box.cget("state") == "readonly"
    pct_box = next(w for w in _walk(frame) if isinstance(w, ctk.CTkCheckBox)
                   and w.cget("text") == "Δ % of reference")
    assert pct_box.cget("state") == "normal" and pct_box.get()
    out = tmp_path / "ref.pzfx"
    monkeypatch.setattr(tg.filedialog, "asksaveasfilename", lambda *a, **k: str(out))
    _button(frame, "Prism… (new file / template)").invoke()
    menus[-1]()
    got = pt.read_tables(str(out))
    assert list(got[f"{HR} · Control"]["columns"]) == ["Pre Stim", "Stim", "Post Stim"]
    assert list(got[f"{gc.pct_name(HR, 'Pre Stim')} · CNO"]["columns"]) == ["Stim", "Post Stim"]
    assert not root.errors


def test_by_condition_pairs_the_recordings_of_one_mouse(root, tmp_path):
    """Conditions from file names fills the Condition of each recording of a
    mouse recorded twice, saved in the table; By Condition then pairs them."""
    from tests.io.test_group_conditions import HR, _table as _cond_table
    path = tmp_path / "g.xlsx"
    _cond_table(path, n=4, set_conditions=False)
    _app, frame = _page(root, {"path": str(path), "analysis": gc.AN_SEGMENTS,
                                "by": gcond.BY_CONDITION, "pairs": gc.PAIRS_REF,
                                "a": "Pre Stim"})
    assert "No animal recorded in two conditions" in _results_text(frame)
    _button(frame, "Conditions from file names").invoke()
    frame.update()
    an = gd.animals_frame(gd.read_sheets(str(path)))
    assert sorted(set(an["condition"])) == ["DMX", "NA"]          # "NA" stays text
    text = _results_text(frame)
    assert f"{HR}: Pre Stim → Stim → Post Stim" in text, text
    assert "DMX" in text and "NA" in text and "condition × segment" in text
    assert not root.errors


def test_by_condition_refuses_the_time_course_with_a_reason(root, tmp_path):
    from tests.io.test_group_conditions import _table as _cond_table
    path = tmp_path / "g.xlsx"
    _cond_table(path, n=2)
    _app, frame = _page(root, {"path": str(path), "analysis": gc.AN_TIME,
                                "by": gcond.BY_CONDITION})
    assert "not yet on the time course" in _results_text(frame)


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    """A throw-away registry and session folder (never the user's profile)."""
    from ecg.io import session as sess
    d = tmp_path / "sessions"
    monkeypatch.setattr(db, "SESSION_DIR", d)
    monkeypatch.setattr(db, "_DB_PATH", d / "ecg_registry.db")
    monkeypatch.setattr(db, "_schema_ready", False)
    monkeypatch.setattr(db, "_schema_retry_at", 0.0)
    monkeypatch.setattr(sess, "SESSION_DIR", d)
    return d


def _saved(tmp_path, name, subject, sex, project, analysed=True, compare=None):
    from ecg.io.loaders import _serialise_results
    from ecg.io.session import _file_fingerprint, save_session
    fp = tmp_path / name
    fp.write_bytes(b"ecg")
    rng = np.random.default_rng(len(name))
    rr = 120 + rng.normal(0, 2, 2000)
    results = {"rr_ms": rr, "rr_t_s": np.cumsum(rr) / 1000,
               "rr_valid": np.ones(len(rr), bool), "hr": {}}
    state = {"recording_fields": {"subject": subject, "sex": sex, "project_name": project},
             "annotations": [{"t_start": 100.0, "t_end": 101.0, "label": "Stim"}]}
    if compare is not None:
        state["compare_segments"] = compare
    if analysed:
        state["results"] = _serialise_results(results)
    sp = save_session(str(fp), state)
    db.upsert_recording(str(fp), _file_fingerprint(str(fp)), str(sp), project_name=project)
    return str(fp)


def test_import_a_project_from_its_saved_sessions(tmp_path, sessions):
    _saved(tmp_path, "a 1146.smr", "1146", "F", "BNST")
    _saved(tmp_path, "b 206.smr", "206", "m", "BNST")
    _saved(tmp_path, "c 300.smr", "300", "F", "BNST", analysed=False)
    _saved(tmp_path, "d 400.smr", "400", "F", "Other")
    assert set(db.project_names()) == {"BNST", "Other"}
    p = str(tmp_path / "g.xlsx")
    n, added, skipped = tg.import_project(p, "BNST")
    assert (n, sorted(added)) == (2, ["1146", "206"])
    assert len(skipped) == 1 and "c 300.smr" in skipped[0] and "Analyze" in skipped[0]
    sh = gd.read_sheets(p)
    an = gd.animals_frame(sh).set_index("subject")
    assert an.loc["206", "sex"] == "M" and an.loc["1146", "file"] == "a 1146.smr"
    assert an.loc["1146", "has_time"] and an.loc["1146", "has_whole"]
    assert len(sh[gd.SHEET_ANNOT]) == 2
    # Imported again: replaced, never doubled.
    n, added, _ = tg.import_project(p, "BNST")
    assert n == 2


def test_a_group_from_saved_sessions_is_held_in_memory(root, tmp_path, sessions, monkeypatch):
    _saved(tmp_path, "a 1146.smr", "1146", "F", "BNST")
    _saved(tmp_path, "b 206.smr", "206", "m", "BNST")
    monkeypatch.setattr(tg, "ask_project", lambda parent, names, configs=None: "BNST")
    monkeypatch.setattr(tg, "show_session_review", lambda *a, **k: None)
    app, frame = _page(root, {"analysis": gc.AN_WHOLE, "by": gc.BY_SEX})
    _button(frame, "From an experiment…").invoke()
    st = app._grouptab_state
    assert st["path"] == "" and st["name"] == "BNST"
    assert not list(tmp_path.glob("*.xlsx"))                 # no file written
    labels = [str(w.cget("text")) for w in _walk(frame) if isinstance(w, ctk.CTkLabel)]
    assert any("BNST (not saved)" in t and "2 animals" in t for t in labels)
    # The page rebuilt (a theme change): the table only in memory comes back.
    frame.destroy()
    app, frame = _page(root, st)
    labels = [str(w.cget("text")) for w in _walk(frame) if isinstance(w, ctk.CTkLabel)]
    assert any("BNST (not saved)" in t and "2 animals" in t for t in labels)
    # A group set in memory, then Save as Excel… writes it.
    combos = [w for w in _walk(frame) if isinstance(w, ctk.CTkComboBox) and w.cget("width") == 130]
    combos[0].set("CNO")
    combos[0]._command("CNO")
    out = tmp_path / "BNST.xlsx"
    monkeypatch.setattr(tg.filedialog, "asksaveasfilename", lambda *a, **k: str(out))
    _button(frame, "Save as Excel…").invoke()
    assert st["path"] == str(out)
    an = gd.animals_frame(gd.read_sheets(str(out)))
    assert len(an) == 2 and "CNO" in set(an["group"])


def test_saved_sessions_bring_their_segments(root, tmp_path, sessions, monkeypatch):
    """From an experiment… fills the Group sheet too: each session's own
    Compare segments rows, or a configuration placed at each session's
    Stim annotation; a review lists what was done with each recording."""
    from ecg.core import segment_plan as sp
    from ecg.io import group_sessions as gs
    rows = {"rows": [["Pre", 40, 100], ["Post", 100, 160]], "stim": "100", "run": None}
    _saved(tmp_path, "a 1146.smr", "1146", "F", "BNST", compare=rows)
    _saved(tmp_path, "b 206.smr", "206", "M", "BNST")            # no rows saved
    review: "list" = []
    sheets, added, _ = tg.project_sheets("BNST", None, review=review)
    seg = sheets[gd.SHEET_SEGMENTS]
    assert list(seg["subject"]) == ["1146"]
    assert seg.loc[0, "start (s) Pre"] == 40 and seg.loc[0, "SDNN (ms) Post"] > 0
    by = {r["subject"]: r for r in review}
    assert by["1146"]["ok"] and "2 segments: rows saved" in by["1146"]["segments"]
    assert not by["206"]["ok"] and "no Compare segments rows" in by["206"]["segments"]
    # a configuration at each session's own Stim annotation (100 s in both)
    cfg = sp.config_from_rows("opto", [("Base", 40, 100), ("Stim", 100, 130)], 100,
                              sp.StimRule("annotation", "Stim", 1))
    review = []
    sheets, _a, _s = tg.project_sheets("BNST", cfg, review=review)
    seg = sheets[gd.SHEET_SEGMENTS].set_index("subject")
    assert sorted(seg.index) == ["1146", "206"]
    assert seg.loc["206", "end (s) Stim"] == 130 and seg.loc["206", "template"] == "opto"
    assert all("1st “Stim” annotation" in r["segments"] for r in review)
    # the tab: the configuration chosen in the dialog, the review shown
    shown = []
    monkeypatch.setattr(sp, "TEMPLATES_PATH", tmp_path / "templates.json")
    sp.save_template(cfg, tmp_path / "templates.json")
    asked = []

    def _ask(parent, names, configs=None):
        asked.append(configs)
        return ("BNST", "opto")
    monkeypatch.setattr(tg, "ask_project", _ask)
    monkeypatch.setattr(tg, "show_session_review", lambda p, proj, rv: shown.append(rv))
    app, frame = _page(root, {"analysis": gc.AN_SEGMENTS, "by": gc.BY_SEX})
    _button(frame, "From an experiment…").invoke()
    assert asked == [["opto"]] and gs.AS_SAVED
    assert len(shown) == 1 and all(r["ok"] for r in shown[0])
    labels = [str(w.cget("text")) for w in _walk(frame) if isinstance(w, ctk.CTkLabel)]
    assert any("2 with segments" in t for t in labels), labels


def _notes(frame) -> str:
    return "\n".join(w.cget("text") for w in _walk(frame) if isinstance(w, ctk.CTkLabel)
                     and "⚠" in str(w.cget("text")))


@pytest.mark.parametrize("typed, expect", [
    ("abc", "not a number"), ("0", "at least 5 s"), ("-30", "at least 5 s"),
    ("3", "at least 5 s")])
def test_an_invalid_bin_size_is_refused_with_a_message(root, tmp_path, typed, expect):
    p = _table(tmp_path, n=4)
    _app, frame = _page(root, {"path": p, "analysis": gc.AN_TIME, "by": gc.BY_GROUP,
                               "stim": "Stim", "bin": typed, "from": "-4", "to": "8",
                               "w0": "0", "w1": "2"})
    text = _results_text(frame)
    assert "Bins (s)" in text and expect in text, text
    assert _button(frame, "Figure…").cget("state") == "disabled"


def test_a_bin_size_off_the_5_s_grid_is_rounded_and_said(root, tmp_path):
    p = _table(tmp_path, n=4)
    _app, frame = _page(root, {"path": p, "analysis": gc.AN_TIME, "by": gc.BY_GROUP,
                               "stim": "Stim", "bin": "32", "from": "-4", "to": "8",
                               "w0": "0", "w1": "2"})
    assert "RM ANOVA" in _results_text(frame)
    assert "rounded to 30 s" in _notes(frame)


def test_recording_lines_lay_the_time_course_out_on_each_annotation():
    rng = np.random.default_rng(0)
    rr = 120 + rng.normal(0, 2, 3000)
    t = np.cumsum(rr) / 1000
    results = {"rr_ms": rr, "rr_t_s": t, "rr_valid": np.ones(len(rr), bool), "hr": {}}
    lines = recording_lines(results, [], [{"t_start": 103.37, "label": "Stim"},
                                          {"t_start": 200.0, "label": "Other"}], [])
    tc = lines[gd.SHEET_TIME]
    # 200 s is on the recording-start grid: two grids, each with every beat.
    assert sorted(set(tc["anchor_s"])) == [0.0, 103.37]
    assert (tc.groupby("anchor_s")["n_rr"].sum() == 3000).all()



def test_recording_lines_grid_named_annotations_and_clear_deleted_ones(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    rr = 120 + rng.normal(0, 2, 3000)
    t = np.cumsum(rr) / 1000
    results = {"rr_ms": rr, "rr_t_s": t, "rr_valid": np.ones(len(rr), bool), "hr": {}}
    # An unnamed annotation cannot be the Time 0: no grid of its own.
    lines = recording_lines(results, [], [{"t_start": 103.37, "label": "Stim"},
                                          {"t_start": 151.11, "label": "  "}], [])
    assert sorted(set(lines[gd.SHEET_TIME]["anchor_s"])) == [0.0, 103.37]
    # A new time course with no annotation any more writes an empty
    # Annotations frame: re-adding drops the deleted Time 0.
    none = recording_lines(results, [], [], [])
    assert gd.SHEET_ANNOT in none and not len(none[gd.SHEET_ANNOT])
    p = str(tmp_path / "g.xlsx")
    gd.add_recording(p, "201", "M", "201.mat", lines)
    gd.add_recording(p, "201", "M", "201.mat", none)
    sh = gd.read_sheets(p)
    an = sh.get(gd.SHEET_ANNOT)
    assert an is None or not len(an)
    # Without results (Compare segments only) the annotations are kept.
    assert gd.SHEET_ANNOT not in recording_lines(None, [], [], [])
    app = _open_recording(tmp_path, monkeypatch)
    app.analysis.annotations = []
    _n, _rep, what = TabGroupMixin._add_open_recording_to_group_table(
        app, str(tmp_path / "h.xlsx"))
    assert "annotations" not in what


def _labels(frame, start):
    return [w.cget("text") for w in _walk(frame) if isinstance(w, ctk.CTkLabel)
            and str(w.cget("text")).startswith(start)]


def test_an_empty_time_0_asks_to_choose_it(root, tmp_path):
    p = _table(tmp_path, n=4)
    _app, frame = _page(root, {"path": p, "analysis": gc.AN_TIME, "by": gc.BY_GROUP,
                               "stim": "Stim", "from": "-4", "to": "8", "w0": "0", "w1": "2"})
    cb = next(w for w in _walk(frame) if isinstance(w, ctk.CTkComboBox)
              and "Stim" in w.cget("values"))
    cb.set("")
    cb._command("")
    text = _results_text(frame)
    assert "Choose the Time 0 annotation" in text and "no annotation" not in text.lower()


def test_a_status_message_is_cleared_by_the_next_run(root, tmp_path):
    p = _table(tmp_path, n=4)
    _app, frame = _page(root, {"path": p, "analysis": gc.AN_WHOLE, "by": gc.BY_GROUP})
    combos = [w for w in _walk(frame) if isinstance(w, ctk.CTkComboBox)
              and w.cget("values") and "Control" in w.cget("values")]
    combos[0].set("Vehicle")
    combos[0]._command("Vehicle")
    # The save runs the analysis: its message stays through that run...
    assert any("group saved" in t for t in _labels(frame, "✓"))
    seg = next(w for w in _walk(frame) if isinstance(w, PillGroup)
               and gc.BY_NONE in w._buttons)
    seg._click(gc.BY_NONE)
    # ...and is gone after the next one.
    assert not any("group saved" in t for t in _labels(frame, "✓"))
    assert gc.ALL_LABEL in _results_text(frame)



def test_the_added_message_is_cleared_by_the_next_user_run(root, tmp_path, monkeypatch):
    rec = _open_recording(tmp_path, monkeypatch)
    p = str(tmp_path / "g.xlsx")
    monkeypatch.setattr(tg.filedialog, "asksaveasfilename", lambda *a, **k: p)
    app, frame = _page(root, {"path": "", "analysis": gc.AN_WHOLE, "by": gc.BY_NONE})
    app._add_open_recording_to_group_table = (
        lambda path, **k: TabGroupMixin._add_open_recording_to_group_table(rec, path, **k))
    app.signal = NS(raw=np.zeros(3), filtered=None, filepath=rec.signal.filepath)
    app._grouptab_on_open()
    _button(frame, "Add open recording…").invoke()
    assert any("added to g.xlsx" in t for t in _labels(frame, "✓"))
    seg = next(w for w in _walk(frame) if isinstance(w, PillGroup)
               and gc.BY_NONE in w._buttons)
    seg._click(gc.BY_SEX)
    # The add ran its own analysis already: the user's first run clears it.
    assert not any("added to" in t for t in _labels(frame, "✓"))


def test_breathing_metrics_go_to_the_whole_recording_sheet(tmp_path, monkeypatch):
    from ecg.experimental.respiration import detect_breaths
    from ecg.ui.tab_group import breathing_rows
    from tests.experimental.test_respiration import FS as BFS, _trace
    app = _open_recording(tmp_path, monkeypatch)
    x, pk, _t = _trace(dur=60.0, breath_hz=2.0)
    app.signal.fs = BFS
    app.detection = NS(rpeaks_ok=pk)
    app.analysis.breathing = detect_breaths(x, BFS, pk)
    app.analysis.breathing_review = []
    from ecg.experimental.respiration import peaks_basis
    app.analysis.breathing_basis = peaks_basis(pk)
    rows = breathing_rows(app)
    assert {r.key for r in rows} >= {"br_rate", "br_n", "rsa_bpm", "hr_lag_s"}
    p = str(tmp_path / "g.xlsx")
    TabGroupMixin._add_open_recording_to_group_table(app, p)
    whole = gd.read_sheets(p)[gd.SHEET_WHOLE]
    assert whole.iloc[0]["Breathing rate (median) (/min)"] == pytest.approx(120, abs=5)
    # found on other peaks: left out, even when only one peak moved
    moved = np.array(pk).copy()
    moved[len(moved) // 2] += 3
    app.detection = NS(rpeaks_ok=moved)
    assert len(moved) == len(pk) and breathing_rows(app) == []
    app.detection = NS(rpeaks_ok=pk)
    assert breathing_rows(app)


def test_the_session_review_lists_every_recording(root):
    win = tg.show_session_review(root, "BNST", [
        {"subject": "1146", "file": "a.smr", "segments": "2 segments: rows saved in the session",
         "ok": True, "notes": []},
        {"subject": "206", "file": "b.smr", "segments": "no Compare segments rows saved",
         "ok": False, "notes": []},
        {"subject": "300", "file": "c.smr", "segments": "1 segment: 'opto' at 100 s",
         "ok": True, "notes": ["Post: beyond the analysed beats (0–90 s)"]}])
    win.update()
    texts = [str(w.cget("text")) for w in _walk(win) if isinstance(w, ctk.CTkLabel)]
    assert any(t.startswith("⚠  no Compare segments") for t in texts)
    assert any("beyond the analysed beats" in t for t in texts)
    win.destroy()


# ── the tab needs no recording open, and says so ──

def _label_text(frame) -> str:
    return "\n".join(w.cget("text") for w in _walk(frame) if isinstance(w, ctk.CTkLabel))


def test_the_page_says_no_recording_is_needed(root, tmp_path):
    p = _table(tmp_path)
    app, frame = _page(root, {"path": p, "analysis": gc.AN_WHOLE, "by": gc.BY_GROUP})
    text = _label_text(frame)
    assert "ACROSS RECORDINGS" in text and tg.GROUP_INTRO in text
    assert tg.recording_line("") in text
    # the whole group analysis runs with no recording open ...
    assert "Control" in _results_text(frame) and not root.errors
    # ... and only Add open recording… waits for one
    assert _button(frame, "Add open recording…").cget("state") == "disabled"
    for b in ("Open Excel…", "From an experiment…"):
        assert _button(frame, b).cget("state") == "normal"


def test_a_recording_opened_while_the_tab_is_shown_is_followed(root, tmp_path):
    app, frame = _page(root, {"path": ""})
    app.signal = NS(raw=None, filtered=None, filepath="")
    TabGroupMixin._refresh_group_recording(app)
    assert _button(frame, "Add open recording…").cget("state") == "disabled"
    app.signal = NS(raw=np.zeros(3), filtered=None, filepath="/data/15 - STIM OPTO NA.smr")
    TabGroupMixin._refresh_group_recording(app)
    frame.update()
    assert _button(frame, "Add open recording…").cget("state") == "normal"
    assert tg.recording_line("15 - STIM OPTO NA.smr") in _label_text(frame)


# ── recordings chosen one by one, and the segment files of each mouse ──

def test_recordings_chosen_one_by_one_make_a_group(root, tmp_path, sessions, monkeypatch):
    """Choose recordings…: ticked saved sessions, whatever their experiment,
    make a group in memory; chosen again later, they join the table open."""
    rows = {"rows": [["Pre", 40, 100], ["Post", 100, 160]], "stim": "100", "run": None}
    a = _saved(tmp_path, "a 1146.smr", "1146", "F", "BNST", compare=rows)
    b = _saved(tmp_path, "b 206.smr", "206", "M", "Other", compare=rows)
    _saved(tmp_path, "c 300.smr", "300", "M", "BNST")
    from ecg.io.group_sessions import AS_SAVED
    offered = []

    def _ask(parent, recs, configs):
        offered.append(sorted(os.path.basename(r["filepath"]) for r in recs))
        return [str(a)], AS_SAVED
    monkeypatch.setattr(tg, "ask_recordings", _ask)
    monkeypatch.setattr(tg, "show_session_review", lambda *a, **k: None)
    app, frame = _page(root, {"analysis": gc.AN_SEGMENTS, "by": gc.BY_SEX})
    _button(frame, "Choose recordings…").invoke()
    assert offered == [["a 1146.smr", "b 206.smr", "c 300.smr"]]
    st = app._grouptab_state
    assert st["path"] == "" and not list(tmp_path.glob("*.xlsx"))
    sheets = st["mem_sheets"]
    assert list(gd.animals_frame(sheets)["subject"]) == ["1146"]
    monkeypatch.setattr(tg, "ask_recordings", lambda parent, recs, configs: ([str(b)], AS_SAVED))
    _button(frame, "Choose recordings…").invoke()
    sheets = st["mem_sheets"]
    assert sorted(gd.animals_frame(sheets)["subject"]) == ["1146", "206"]
    assert len(sheets[gd.SHEET_SEGMENTS]) == 2
    assert not root.errors


def test_segment_files_of_each_mouse_fill_the_group_sheet(root, tmp_path, monkeypatch):
    import copy
    from ecg.io import segment_export as se
    from tests.io.test_segment_export import _result
    res = _result(2)
    paths = []
    for i, (subject, dt, extra) in enumerate((("M1", 0.0, 0.0), ("M2", 500.0, 0.0),
                                               ("M3", 0.0, 90.0))):
        r = copy.deepcopy(res)
        for s in r.segs:
            s["t_lo"] += dt
            s["t_hi"] += dt
        r.segs[1]["t_hi"] += extra
        r.subject, r.filepath = subject, f"D:/x/{subject}.mat"
        p = tmp_path / f"{subject} - segments.xlsx"
        se.write_xlsx(r, str(p))
        paths.append(str(p))
    shown = []
    monkeypatch.setattr(tg.filedialog, "askopenfilenames", lambda *a, **k: tuple(paths))
    monkeypatch.setattr(tg, "show_session_review", lambda p, t, rv: shown.append(rv))
    app, frame = _page(root, {"analysis": gc.AN_SEGMENTS, "by": gc.BY_NONE})
    _button(frame, "Add segment files…").invoke()
    sheets = app._grouptab_state["mem_sheets"]
    seg = sheets[gd.SHEET_SEGMENTS]
    assert list(seg["subject"]) == ["M1", "M2", "M3"]
    assert "Mean HR (bpm) After" in seg.columns
    # M3's After is 90 s longer: said, but added all the same
    (rv,) = shown
    assert [bool(r["notes"]) for r in rv] == [False, False, True]
    assert any("1 with other windows" in str(w.cget("text")) for w in _walk(frame)
               if isinstance(w, ctk.CTkLabel))
    # the whole group analysis runs on them, with no recording open
    assert "Before" in _results_text(frame) and not root.errors



def _slot_page(root, state):
    app = NS(_bind_hover_tip=lambda *a, **k: None, _slots={}, _grouptab_state=state)
    frame = ctk.CTkFrame(root)
    frame.pack(fill="both", expand=True)
    TabGroupMixin._build_group_page(app, frame)
    frame.update()
    slot = app._slots["group_tab"]
    pills = next(w for w in _walk(frame) if isinstance(w, PillGroup)
                 and tg.FIG_ALL_SEGMENTS in w._buttons)

    def ticks():
        slot.flush()
        return [t.get_text() for t in slot.fig.axes[0].get_xticklabels()]
    return app, frame, pills, ticks


def test_the_figure_shows_every_segment_or_the_pair(root, tmp_path):
    """Three segments or more in One pair: the figure shows them all at
    once (a square per segment: the group mean ± SEM), or the pair."""
    from tests.io.test_group_compare import _segments_table
    p = tmp_path / "g.xlsx"
    _segments_table(p)
    app, frame, pills, ticks = _slot_page(root, {
        "path": str(p), "analysis": gc.AN_SEGMENTS, "by": gc.BY_NONE,
        "pairs": gc.PAIRS_ONE, "a": "Pre 1", "b": "Post 1"})
    assert pills.winfo_manager() and app._grouptab_state["fig_all"]
    assert ticks() == ["Pre 1", "Post 1", "Pre 5", "Post 5"]
    pills._click(tg.FIG_PAIR)
    assert not app._grouptab_state["fig_all"]
    assert len(ticks()) == 2


def test_the_pair_view_does_not_compute_every_segment(root, tmp_path, monkeypatch):
    from tests.io.test_group_compare import _segments_table
    p = tmp_path / "g.xlsx"
    _segments_table(p)
    calls = []
    real = gc.analyse_segments_vs_reference
    monkeypatch.setattr(gc, "analyse_segments_vs_reference",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    app, frame, pills, ticks = _slot_page(root, {
        "path": str(p), "analysis": gc.AN_SEGMENTS, "by": gc.BY_NONE,
        "pairs": gc.PAIRS_ALL, "fig_all": False})
    assert pills.winfo_manager() and not calls and len(ticks()) == 2
    pills._click(tg.FIG_ALL_SEGMENTS)
    assert calls == [1] and len(ticks()) == 4


def test_by_condition_one_pair_shows_every_segment(root, tmp_path):
    """15 DMX / 15 NA by condition, One pair on Pre Stim / Stim: the figure
    can still show Pre Stim, Stim and Post Stim at once."""
    from tests.io.test_group_conditions import _table as _cond_table
    path = tmp_path / "g.xlsx"
    _cond_table(path, n=4)
    app, frame, pills, ticks = _slot_page(root, {
        "path": str(path), "analysis": gc.AN_SEGMENTS, "by": gcond.BY_CONDITION,
        "pairs": gc.PAIRS_ONE, "a": "Pre Stim", "b": "Stim"})
    assert pills.winfo_manager()
    assert ticks() == ["Pre Stim", "Stim", "Post Stim"]
    pills._click(tg.FIG_PAIR)
    assert ticks() == ["Pre Stim", "Stim"]
    assert not root.errors
