"""Experiments: a folder per experiment, its mouse, group and segmentation
files (ecg.io.experiments)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ecg.io import experiments as ex
from ecg.io import group_data as gd


def test_create_lists_and_finds(tmp_path):
    exp = ex.create("Opto BNST", "2026-12-16", tmp_path)
    assert exp.folder == str(tmp_path / "2026-12-16 Opto BNST")
    assert json.loads((tmp_path / "2026-12-16 Opto BNST" / ex.INFO_FILE).read_text()) == {
        "name": "Opto BNST", "date": "2026-12-16"}
    assert ex.last_parent() == str(tmp_path)
    other = ex.create("CNO", "2026-12-17", tmp_path)
    assert [e.name for e in ex.known()] == ["CNO", "Opto BNST"]      # last used first
    assert ex.find("opto bnst") == exp and ex.find("") is None and ex.find("x") is None
    ex.remember(exp)
    assert ex.known()[0] == exp
    assert exp.label == "Opto BNST (2026-12-16)" and other.group_path.name == "CNO - group.xlsx"


def test_a_name_is_needed_and_a_folder_is_not_taken_from_another(tmp_path):
    with pytest.raises(ValueError):
        ex.create("  ", "2026-12-16", tmp_path)
    ex.create("A", "", tmp_path)
    (tmp_path / "B").mkdir()
    (tmp_path / "B" / ex.INFO_FILE).write_text(json.dumps({"name": "Other"}))
    with pytest.raises(ValueError, match="Other"):
        ex.create("B", "", tmp_path)


def test_a_moved_or_deleted_folder_leaves_the_list_and_a_copied_one_opens(tmp_path):
    exp = ex.create("Opto", "2026-12-16", tmp_path / "a")
    (tmp_path / "a" / "2026-12-16 Opto" / ex.INFO_FILE).unlink()
    assert ex.known() == []
    copied = tmp_path / "b"
    copied.mkdir()
    (copied / ex.INFO_FILE).write_text(json.dumps({"name": "Opto", "date": "2026-12-16"}))
    got = ex.read_folder(copied)
    assert got is not None and got.name == exp.name and got.folder == str(copied)
    assert ex.read_folder(tmp_path / "nothing") is None


def test_file_names_are_safe_and_say_who():
    exp = ex.Experiment("Opto: BNST/2", "2026-12-16", "/x")
    assert exp.group_path.name == "Opto BNST 2 - group.xlsx"
    assert exp.segments_path("Pre/Post").name == "Opto BNST 2 - segments Pre Post.xlsx"
    assert exp.mouse_stem("1146", "F", r"D:\data\Stim BNST - 1146 F.smr") == \
        "1146 F - Stim BNST - 1146 F"
    assert exp.mouse_stem("", "", "/d/rec.mat") == "rec"
    assert ex.safe_name("  ..  ") == "untitled"


def test_the_segmentation_is_the_configuration_its_windows_are():
    cfg = SimpleNamespace(name="Stim 1 min", windows=(
        SimpleNamespace(label="Pre", ref="start", lo=-60.0, hi=0.0),
        SimpleNamespace(label="Post", ref="start", lo=0.0, hi=60.0)))
    rows = [("Pre", 1740.0, 1800.0), ("Post", 1800.0, 1860.0)]
    assert ex.segmentation_name(rows, 1800.0, [cfg]) == "Stim 1 min"
    assert ex.segmentation_name(rows, 1700.0, [cfg]) == "Pre - Post"   # not at its stim
    assert ex.segmentation_name(rows, None, [cfg]) == "Pre - Post"
    assert ex.segmentation_name([], None) == "segments"


def _lines():
    return {
        gd.SHEET_WHOLE: pd.DataFrame([{"metric": "mean_hr", "value": 600.0}]),
        gd.SHEET_TIME: pd.DataFrame([{"t": 0.0, "n": 10}]),
        gd.SHEET_SEGMENTS: pd.DataFrame([{"Pre mean_hr": 600.0, "Post mean_hr": 650.0}]),
    }


def test_the_group_file_holds_the_whole_signal_and_the_segments_their_own_file(tmp_path):
    exp = ex.create("Opto", "2026-12-16", tmp_path)
    written = ex.write_tables(exp, "1146", "F", "/d/1146 F.smr", _lines(), "Stim 1 min")
    seg_path = exp.segments_path("Stim 1 min")
    assert [w for w in written if w.endswith(".xlsx")] == [str(exp.group_path), str(seg_path)]
    assert str(exp.group_path.with_suffix(".pzfx")) in written     # Prism beside it
    group = gd.read_sheets(str(exp.group_path))
    assert gd.SHEET_SEGMENTS not in group and len(group[gd.SHEET_ANIMALS]) == 1
    assert len(group[gd.SHEET_WHOLE]) == 1
    seg = gd.read_sheets(str(seg_path))
    assert set(seg) == {gd.SHEET_ANIMALS, gd.SHEET_SEGMENTS} and len(seg[gd.SHEET_SEGMENTS]) == 1
    # A second recording joins; the same recording again replaces its lines.
    ex.write_tables(exp, "1150", "M", "/d/1150 M.smr", _lines(), "Stim 1 min")
    ex.write_tables(exp, "1146", "F", "/d/1146 F.smr", _lines(), "Stim 1 min")
    assert len(gd.read_sheets(str(exp.group_path))[gd.SHEET_ANIMALS]) == 2
    assert len(gd.read_sheets(str(seg_path))[gd.SHEET_SEGMENTS]) == 2
    # No comparison: the group file only.
    lines = _lines()
    lines.pop(gd.SHEET_SEGMENTS)
    assert ex.write_tables(exp, "1151", "M", "/d/1151 M.smr", lines, None) == [
        str(exp.group_path), str(exp.group_path.with_suffix(".pzfx"))]
    files = ex.files_of(exp)
    assert files["group"] == [str(exp.group_path)] and files["segments"] == [str(seg_path)]


def test_long_names_stay_distinct():
    a = "x" * 90 + " mouse A"
    b = "x" * 90 + " mouse B"
    na, nb = ex.safe_name(a), ex.safe_name(b)
    assert len(na) <= 80 and len(nb) <= 80
    assert na != nb
    assert ex.safe_name(a) == na          # stable
    assert ex.safe_name("short name") == "short name"


def test_two_comparisons_of_one_segmentation_have_two_tags():
    rows = [("Pre", 1740.0, 1800.0), ("Post", 1800.0, 1860.0)]
    assert ex.comparison_tag(rows, 1800.0) == "stim 1800 s"
    assert ex.comparison_tag(rows, 3600.5) == "stim 3600.5 s"
    assert ex.comparison_tag(rows, None) == "from 1740 s"
    assert ex.comparison_tag([], None) == ""


def test_one_folder_per_mouse(tmp_path):
    exp = ex.create("Opto", "2026-12-16", tmp_path)
    # Raw file elsewhere: <experiment>/<subject> <sex>/
    assert exp.mouse_dir("1146", "F", str(tmp_path / "raw" / "a.smr")) == \
        Path(exp.folder) / "1146 F"
    assert exp.mouse_dir("", "", str(tmp_path / "raw" / "rec 12.smr")) == \
        Path(exp.folder) / "rec 12"
    # Raw file already in a mouse folder of the experiment: that folder.
    own = Path(exp.folder) / "Souris 1146"
    own.mkdir()
    assert exp.mouse_dir("1146", "F", str(own / "a.smr")).resolve() == own.resolve()
    # Raw file at the experiment's top: a mouse folder all the same.
    assert exp.mouse_dir("1146", "F", str(Path(exp.folder) / "a.smr")) == \
        Path(exp.folder) / "1146 F"


def test_an_existing_folder_becomes_the_experiment_its_files_belong_to(tmp_path):
    folder = tmp_path / "2026-11-02 Opto NA"
    (folder / "Souris 15").mkdir(parents=True)
    raw = folder / "Souris 15" / "15 NA.smr"
    raw.write_bytes(b"")
    assert ex.containing(str(raw)) is None
    exp = ex.adopt(folder)
    assert (exp.name, exp.date) == ("Opto NA", "2026-11-02")
    assert ex.read_folder(folder) == exp
    assert ex.containing(str(raw)) == exp
    assert ex.containing(str(tmp_path / "elsewhere.smr")) is None
    assert exp.mouse_dir("15", "", str(raw)).resolve() == (folder / "Souris 15").resolve()
    plain = tmp_path / "Pilot"
    plain.mkdir()
    assert (ex.adopt(plain).name, ex.adopt(plain).date) == ("Pilot", "")


def _fake_app(tmp_path, autonomic=True, confirm=True):
    status: "list" = []

    def write_excel(path):
        Path(path).write_bytes(b"x")

    return SimpleNamespace(
        signal=SimpleNamespace(filepath=str(tmp_path / "rec 1146 F.smr")),
        analysis=SimpleNamespace(results=None),
        _current_comparison=lambda: None,
        export_ctrl=SimpleNamespace(autonomic_only=lambda: autonomic,
                                    _confirm_while_computing=lambda: confirm,
                                    write_excel=write_excel,
                                    write_prism=lambda *a: pytest.fail("no Prism")),
        _group_lines_of_open_recording=lambda: ("1146", "F", str(tmp_path / "rec.smr"), {}),
        _set_status=lambda *a: status.append(a), status=status)


def test_save_results_autonomic_alone_and_while_computing(tmp_path, monkeypatch):
    from ecg.ui import experiment_controller as ec
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(ec, "current", lambda app: None)
    monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda *a, **k: str(out))
    # Still computing and the user prefers to wait: nothing asked, nothing written.
    assert ec.save_results(_fake_app(tmp_path, confirm=False)) == []
    assert list(out.iterdir()) == []
    # Time course > Autonomic alone (before Analyze): its workbook is saved.
    written = ec.save_results(_fake_app(tmp_path))
    assert [Path(p).name for p in written] == ["1146 F - rec.xlsx"]
    # Nothing computed at all: nothing to save.
    assert ec.save_results(_fake_app(tmp_path, autonomic=False)) == []
