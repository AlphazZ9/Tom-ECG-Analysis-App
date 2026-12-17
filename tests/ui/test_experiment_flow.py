"""The experiment of a recording in the app (ecg.ui.experiment_controller):
asked when the file is opened, its files written by Save results (not by
Save Session), and brought back with the session without asking."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pytest

from ecg.io import analyze_all_prefs
from ecg.io import experiments as ex
from ecg.io import group_data as gd
from ecg.ui import unsaved


@pytest.fixture
def session_dir(tmp_path, monkeypatch):
    from ecg.io import session as session_io
    d = tmp_path / "sessions"
    monkeypatch.setattr(session_io, "SESSION_DIR", d)
    return d


def _recordings(folder, n=2) -> "list[str]":
    import scipy.io
    from tests.helpers import make_synth_ecg
    out = []
    for i in range(n):
        sig, fs, _ = make_synth_ecg(n_beats=300, fs=2000.0, rr_ms=110.0, seed=i)
        p = os.path.join(str(folder), f"rec{i} 11{i}{i} F.mat")
        scipy.io.savemat(p, {"ECG": sig, "fs": fs})
        out.append(p)
    return out


def _drive(app, steps, timeout=120):
    """Run *steps* ((action, done or None)) inside the app's main loop."""
    errors: "list" = []
    app.report_callback_exception = lambda e, v, tb: errors.append(v)

    def busy():
        return bool(getattr(app, "_async_busy", False) or getattr(app, "_br_busy", False)
                    or getattr(app.ui, "running_modules", None))

    def start(i):
        if i == len(steps):
            app.quit()
            return
        steps[i][0]()
        t0 = time.time()
        app.after(300, lambda: wait(i, t0))

    def wait(i, t0):
        done = steps[i][1]
        if (busy() or (done is not None and not done())) and time.time() - t0 < timeout:
            app.after(100, lambda: wait(i, t0))
            return
        if time.time() - t0 >= timeout:
            errors.append(f"step {i} timed out")
        app.after(300, lambda: start(i + 1))
    app.update()
    app.after(500, lambda: start(0))
    app.mainloop()
    return errors


def test_experiment_asked_at_open_files_written_at_save_and_restored(
        tmp_path, session_dir, monkeypatch):
    import tkinter as tk
    from tkinter import messagebox
    from ecg.ui.tab_keys import TAB_COMPARE
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)     # restore
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: False)  # don't save
    analyze_all_prefs.save({"intervals": False, "breathing": False})
    paths = _recordings(tmp_path)
    exp = ex.create("Opto BNST", "2026-12-16", tmp_path / "experiments")
    try:
        from ecg.ui.app import ECGApp
        app = ECGApp()
    except tk.TclError:
        pytest.skip("no display")
    log: "list" = []

    def dialog_open():
        d = getattr(app, "_experiment_dialog", None)
        return d is not None and bool(d.winfo_exists())

    def pick(folder):
        def _pick():
            d = app._experiment_dialog
            log.append(("choices", list(d._exps)))
            d._var.set(folder)
            d._ok()
        return _pick

    def compare():
        rows = [["Pre", 0, 15], ["Post", 15, 30]]
        app._restore_compare_setup({"rows": rows, "run": {"rows": rows, "block_s": 10}})
        app.tabs.set(TAB_COMPARE)

    def save_then_edit():
        app._save_session()
        # Edited while the session is written: still unsaved afterwards.
        app.analysis.noise_regions.append({"t_start": 2.0, "t_end": 3.0, "note": ""})

    def files():
        return sorted(str(p.relative_to(exp.folder)) for p in Path(exp.folder).rglob("*.*")
                      if p.name != ex.INFO_FILE)

    isolated = tmp_path / "isolated results"
    isolated.mkdir()
    monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda *a, **k: str(isolated))

    steps = [
        (lambda: app._load_path(paths[0]), dialog_open),
        (pick(exp.folder), None),
        (lambda: log.append(("header", app.lbl_topbar_project.cget("text"))), None),
        (app._preview, lambda: app.detection.rpeaks_ok is not None),
        (app._analyze_all, lambda: getattr(app, "_analyze_all_pipeline", None) is None),
        (compare, lambda: app._current_comparison() is not None),
        (save_then_edit, None),
        (lambda: log.append(("unsaved after save", unsaved.has_unsaved_work(app))), None),
        # Save Session writes no result file; Save results does.
        (lambda: log.append(("files after Save Session", files())), None),
        (app._save_results, None),
        # The second recording: no experiment (an isolated recording).
        (lambda: app._load_path(paths[1]), dialog_open),
        (pick(""), None),
        (lambda: log.append(("header", app.lbl_topbar_project.cget("text"))), None),
        (app._preview, lambda: app.detection.rpeaks_ok is not None),
        (app._analyze_all, lambda: getattr(app, "_analyze_all_pipeline", None) is None),
        (app._save_session, None),
        (app._save_results, None),          # no experiment: the folder asked for
        # The first again: its session brings the experiment back, no question.
        (lambda: app._load_path(paths[0]),
         lambda: app.signal.filepath == paths[0] and app.analysis.results is not None),
        (lambda: log.append(("restored", app.ent_project_name.get(), dialog_open())), None),
    ]
    try:
        errors = _drive(app, steps)
    finally:
        app.destroy()
    assert errors == []
    assert log == [("choices", [exp.folder]), ("header", "Opto BNST"),
                   ("unsaved after save", True),
                   ("files after Save Session", []),
                   ("choices", [exp.folder]), ("header", "No experiment"),
                   ("restored", "Opto BNST", False)]
    mice = sorted(os.listdir(Path(exp.folder) / "1100 F"))
    assert mice == ["1100 F - rec0 1100 F - segments Pre - Post (from 0 s).pzfx",
                    "1100 F - rec0 1100 F - segments Pre - Post (from 0 s).xlsx",
                    "1100 F - rec0 1100 F.pzfx", "1100 F - rec0 1100 F.xlsx"]
    # The group and segmentation files have their Prism file beside them.
    assert exp.group_path.with_suffix(".pzfx").exists()
    from ecg.io.prism_template import read_tables
    seg_tables = read_tables(str(exp.segments_path("Pre - Post").with_suffix(".pzfx")))
    assert seg_tables and all(set(t["columns"]) == {"Pre", "Post"}
                              for t in seg_tables.values())
    assert read_tables(str(exp.group_path.with_suffix(".pzfx")))
    assert sorted(os.listdir(isolated)) == ["1111 F - rec1 1111 F.pzfx",
                                            "1111 F - rec1 1111 F.xlsx"]
    group = gd.read_sheets(str(exp.group_path))
    assert list(group[gd.SHEET_ANIMALS]["subject"].astype(str)) == ["1100"]
    assert gd.SHEET_SEGMENTS not in group and len(group[gd.SHEET_WHOLE]) == 1
    seg = gd.read_sheets(str(exp.segments_path("Pre - Post")))
    assert len(seg[gd.SHEET_SEGMENTS]) == 1
    wb = pd.read_excel(Path(exp.folder) / "1100 F" / "1100 F - rec0 1100 F.xlsx", sheet_name=None)
    assert len(wb) > 3
