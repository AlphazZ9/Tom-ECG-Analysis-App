"""The experiment of a recording in the app (ecg.ui.experiment_controller):
asked when the file is opened, kept by the session (brought back without
asking), and the Group tab's From an experiment… made from its mice. No
result file is written by the app."""
from __future__ import annotations

import os
import time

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


def test_experiment_asked_at_open_kept_by_the_session_and_grouped(
        tmp_path, session_dir, monkeypatch):
    import tkinter as tk
    from tkinter import messagebox
    from ecg.io import db
    from ecg.ui import tab_group as tg
    from ecg.ui.tab_keys import TAB_COMPARE
    monkeypatch.setattr(db, "_DB_PATH", session_dir / "ecg_registry.db")
    monkeypatch.setattr(db, "_schema_ready", False)
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)     # restore
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *a, **k: False)  # don't save
    analyze_all_prefs.save({"intervals": False, "breathing": False})
    paths = _recordings(tmp_path)
    exp = ex.create("Opto BNST", "2026-12-16")
    try:
        from ecg.ui.app import ECGApp
        app = ECGApp()
    except tk.TclError:
        pytest.skip("no display")
    log: "list" = []

    def dialog_open():
        d = getattr(app, "_experiment_dialog", None)
        return d is not None and bool(d.winfo_exists())

    def pick(name):
        def _pick():
            d = app._experiment_dialog
            log.append(("choices", list(d._exps)))
            d._var.set(name)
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

    steps = [
        (lambda: app._load_path(paths[0]), dialog_open),
        (pick(exp.name), None),
        (lambda: log.append(("header", app.lbl_topbar_project.cget("text"))), None),
        (app._preview, lambda: app.detection.rpeaks_ok is not None),
        (app._analyze_all, lambda: getattr(app, "_analyze_all_pipeline", None) is None),
        (compare, lambda: app._current_comparison() is not None),
        (save_then_edit, None),
        (lambda: log.append(("unsaved after save", unsaved.has_unsaved_work(app))), None),
        # The second recording: no experiment (an isolated recording).
        (lambda: app._load_path(paths[1]), dialog_open),
        (pick(""), None),
        (lambda: log.append(("header", app.lbl_topbar_project.cget("text"))), None),
        (app._preview, lambda: app.detection.rpeaks_ok is not None),
        (app._analyze_all, lambda: getattr(app, "_analyze_all_pipeline", None) is None),
        (app._save_session, None),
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
    assert log == [("choices", [exp.name]), ("header", "Opto BNST"),
                   ("unsaved after save", True),
                   ("choices", [exp.name]), ("header", "No experiment"),
                   ("restored", "Opto BNST", False)]
    # The app wrote no result file of its own.
    assert not [p for p in tmp_path.rglob("*") if p.suffix in (".xlsx", ".pzfx")]
    # The experiment's group: its one recording, from the saved session.
    assert db.project_names() == ["Opto BNST"]
    sheets, added, _skipped = tg.project_sheets("Opto BNST")
    assert added == ["1100"]
    assert list(gd.animals_frame(sheets)["subject"].astype(str)) == ["1100"]


def test_rename_and_delete_in_the_dialog(tmp_path, monkeypatch):
    import tkinter as tk
    from tkinter import messagebox

    from ecg.io import db
    # A throw-away registry: never the recordings of this computer.
    monkeypatch.setattr(db, "_DB_PATH", tmp_path / "ecg_registry.db")
    monkeypatch.setattr(db, "_schema_ready", False)
    monkeypatch.setattr(db, "_schema_retry_at", 0.0)

    import customtkinter as ctk
    from ecg.ui.experiment_dialog import NONE, ExperimentDialog
    ex.create("Opto", "2026-12-16")
    ex.create("Pilot", "")
    try:
        root = ctk.CTk()
    except tk.TclError:
        pytest.skip("no display")
    got: "list" = []
    try:
        d = ExperimentDialog(root, "a.smr", "Opto", on_choose=got.append,
                             on_rename=lambda o, n: got.append(("renamed", o, n)))
        root.update()
        assert d._var.get() == "Opto"
        # A session being saved would write the old name back: wait.
        told: "list" = []
        monkeypatch.setattr(messagebox, "showinfo", lambda *a, **k: told.append(a))
        app_ = d._app
        d._app = type("Busy", (), {"_async_busy": True})()
        d._rename(d._exps["Opto"], "Opto BNST", "")
        assert told and [e.name for e in ex.known()] == ["Pilot", "Opto"]
        d._app = app_
        d._edit(d._rows["Opto"], d._exps["Opto"])
        ent_n, ent_d, ok = d._editing
        ent_n.delete(0, "end")
        ent_n.insert(0, "Opto BNST")
        ok()
        assert got == [("renamed", "Opto", "Opto BNST")]
        assert d._var.get() == "Opto BNST"                     # still the one picked
        assert [e.name for e in ex.known()] == ["Pilot", "Opto BNST"]
        monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
        d._delete(d._exps["Opto BNST"])
        assert list(d._exps) == ["Pilot"] and d._var.get() == NONE
        d._ok()
        assert got[-1] is None                                  # no experiment
    finally:
        root.destroy()
