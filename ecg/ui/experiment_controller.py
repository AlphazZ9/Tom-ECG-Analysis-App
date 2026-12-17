"""The recording's experiment in the app (ecg.io.experiments): asked when a
recording is opened, shown in the header (click it to change), and its
files written by Save results (apart from Save Session, which keeps the
work and writes no result file):

* in the mouse's folder (<experiment>/<subject> <sex>/, or the recording's
  own folder when it lies in the experiment): the mouse file
  <subject> <sex> - <file>.xlsx and .pzfx, the same
  workbook and Prism file as the Report tab's exports (whole recording,
  the last comparison, breathing...), and one file per Compare segments
  comparison (Excel and Prism);
* the experiment's group file: this recording's whole-signal lines
  (Whole, TimeCourse, Annotations, Events), as Add open recording writes;
* the file of the segmentation: the last Compare segments comparison, one
  row per recording, named after the saved configuration its windows are
  (else after the segment labels).

The experiment is the recording's Project (Recording sheet), which the
session keeps: a restored session brings its experiment back without
asking.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

from ecg.io import experiments as ex

log = logging.getLogger("ecg")


def current(app: Any) -> "Optional[ex.Experiment]":
    ent = getattr(app, "ent_project_name", None)
    name = ent.get().strip() if ent is not None else ""
    return ex.find(name) if name else None


def set_experiment(app: Any, exp: "Optional[ex.Experiment]") -> None:
    """Make *exp* (None: no experiment) the recording's."""
    ent = getattr(app, "ent_project_name", None)
    if ent is not None:
        ent.delete(0, "end")
        if exp is not None:
            ent.insert(0, exp.name)
    if exp is not None:
        ex.remember(exp)
    app._session_dirty = True
    on_change = getattr(app, "_on_project_name_change", None)
    if callable(on_change):
        on_change()
    from ecg.ui import theme
    if exp is None:
        app._set_status("No experiment: an isolated recording (Save results asks "
                        "where its files go)", theme.MUTED)
    else:
        app._set_status(f"Experiment: {exp.label} — Save results writes its files",
                        theme.GREEN)


def ask(app: Any) -> None:
    """The experiment dialog for the recording open."""
    from ecg.ui.experiment_dialog import ExperimentDialog
    fp = getattr(app.signal, "filepath", None) or ""
    ent = getattr(app, "ent_project_name", None)
    cur = ent.get().strip() if ent is not None else ""
    app._experiment_dialog = ExperimentDialog(
        app, os.path.basename(fp) or "No recording open", cur,
        on_choose=lambda exp: set_experiment(app, exp))


def after_open(app: Any, project: "Optional[str]" = None) -> None:
    """A recording was opened (*project*: the one its restored session holds).
    Its experiment, when the session names a known one or the file lies in
    a known experiment's folder; else asked, once per file (not again when
    another channel of it is loaded)."""
    fp = getattr(app.signal, "filepath", None)
    if not fp:
        return
    on_change = getattr(app, "_on_project_name_change", None)
    if callable(on_change):
        on_change()                           # "No experiment" until one is chosen
    exp = ex.find(project) if project else None
    if exp is None and not project:
        exp = ex.containing(fp)               # the raw file kept in the experiment
    if exp is not None:
        app._experiment_asked_for = fp
        ent = getattr(app, "ent_project_name", None)
        if ent is not None and ent.get().strip() != exp.name:
            set_experiment(app, exp)
        else:
            ex.remember(exp)
        return
    if getattr(app, "_experiment_asked_for", None) == fp:
        return
    app._experiment_asked_for = fp
    app.after(50, lambda: ask(app) if getattr(app.signal, "filepath", None) == fp else None)


def save_results(app: Any) -> "list[str]":
    """Save results (toolbar, Ctrl+Shift+S): the recording's result files,
    apart from Save Session (which keeps the work, not the results). In the
    experiment's folder when there is one; for an isolated recording, in a
    folder asked for (the recording's own folder first)."""
    from tkinter import filedialog

    from ecg.ui import theme
    fp = getattr(app.signal, "filepath", None)
    if not fp:
        return []
    if (app.analysis.results is None and app._current_comparison() is None
            and not app.export_ctrl.autonomic_only()):
        app._set_status("Nothing to save yet: run Analyze all (or a comparison) first.",
                        theme.ORANGE)
        return []
    # Still computing: the files would miss those results (as an export).
    if not app.export_ctrl._confirm_while_computing():
        return []
    if current(app) is not None:
        return write_files(app)
    folder = filedialog.askdirectory(
        parent=app, title="Where to save this recording's results (no experiment)",
        initialdir=os.path.dirname(str(fp)) or None)
    if not folder:
        return []
    return write_files(app, folder=folder)


def write_files(app: Any, folder: "Optional[str]" = None) -> "list[str]":
    """The result files of the recording open: in the experiment's folder
    (the mouse's folder, the group and segmentation files), or with *folder*
    (an isolated recording) the mouse's files only, in *folder*. Returns
    the files written. A file that cannot be written (open in Excel...) is
    named in the status line."""
    exp = current(app) if folder is None else None
    if (exp is None and folder is None) or getattr(app.signal, "filepath", None) is None:
        return []
    from ecg.io.safe_write import replacing
    from ecg.ui import theme
    written: "list[str]" = []
    failed: "list[str]" = []
    subject, sex, filepath, lines = app._group_lines_of_open_recording()
    stem = ex.mouse_stem(subject, sex, filepath)
    mdir = Path(folder) if exp is None else exp.mouse_dir(subject, sex, filepath)
    root = str(folder) if exp is None else exp.folder
    if app.analysis.results is not None or app.export_ctrl.autonomic_only():
        mdir.mkdir(parents=True, exist_ok=True)
        xlsx = mdir / f"{stem}.xlsx"
        try:
            with replacing(str(xlsx)) as tmp:
                app.export_ctrl.write_excel(tmp)      # Autonomic alone before Analyze
            written.append(str(xlsx))
        except Exception as exc:
            log.warning("results: mouse Excel file not written (%s)", type(exc).__name__)
            failed.append(xlsx.name)
    if app.analysis.results is not None:
        pzfx = mdir / f"{stem}.pzfx"
        try:
            with replacing(str(pzfx)) as tmp:
                app.export_ctrl.write_prism(tmp, subject or stem)
            written.append(str(pzfx))
        except Exception as exc:
            log.warning("results: mouse Prism file not written (%s)", type(exc).__name__)
            failed.append(pzfx.name)
    comparison = getattr(app, "_current_comparison", lambda: None)()
    seg_name = None
    if comparison is not None:
        seg_name = segmentation_of(app, comparison)
        w, f = _write_mouse_segments(app, mdir, subject, sex, filepath, comparison, seg_name)
        written += w
        failed += f
    if exp is not None:
        try:
            written += ex.write_tables(exp, subject, sex, filepath, lines, seg_name)
        except Exception as exc:
            log.warning("experiment: group files not written (%s)", type(exc).__name__)
            failed.append("group / segments (close them in Excel)")
    where = f"experiment {exp.name}" if exp is not None else os.path.basename(root) or root
    names = ", ".join(os.path.relpath(p, root) for p in written)
    if failed:
        app._set_status(f"Results — {where}: not written: {', '.join(failed)}"
                        + (f"; written: {names}" if names else ""), theme.ORANGE)
    elif written:
        app._set_status(f"Results saved — {where}: {names}", theme.GREEN)
    return written


def _write_mouse_segments(app: Any, mdir: Path, subject: str, sex: str,
                          filepath: str, comparison: Any, seg_name: str
                          ) -> "tuple[list[str], list[str]]":
    """The mouse's Compare segments result in its folder, one file per
    segmentation (Excel and Prism, as the tab's Export buttons write them)."""
    from datetime import datetime

    from ecg.io.safe_write import replacing
    from ecg.io.segment_export import write_pzfx, write_xlsx
    written: "list[str]" = []
    failed: "list[str]" = []
    mdir.mkdir(parents=True, exist_ok=True)
    rows = [(c.get("label", ""), c.get("t_lo", 0.0), c.get("t_hi", 0.0))
            for c in getattr(comparison, "segs", None) or []]
    tag = ex.comparison_tag(rows, _stim_of(app))
    stem = ex.mouse_segments_stem(subject, sex, filepath,
                                  f"{seg_name} ({tag})" if tag else seg_name)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    if subject:
        comparison.subject = subject
    for ext, write in ((".xlsx", write_xlsx), (".pzfx", write_pzfx)):
        path = mdir / f"{stem}{ext}"
        try:
            with replacing(str(path)) as tmp:
                write(comparison, tmp, exported_at=stamp)
            written.append(str(path))
        except Exception as exc:
            log.warning("results: comparison %s file not written (%s)", ext, type(exc).__name__)
            failed.append(path.name)
    return written, failed


def _stim_of(app: Any) -> "Optional[float]":
    """The Stim at of the Compare segments tab (s), None when empty."""
    snap = getattr(app, "_compare_setup_snapshot", None)
    try:
        setup = snap() if callable(snap) else None
        txt = str((setup or {}).get("stim") or "").strip().replace(",", ".")
        return float(txt) if txt else None
    except (TypeError, ValueError):
        return None


def segmentation_of(app: Any, comparison: Any) -> str:
    """The name of the comparison's segmentation (ex.segmentation_name)."""
    rows = [(s.get("label", ""), s.get("t_lo", 0.0), s.get("t_hi", 0.0))
            for s in getattr(comparison, "segs", None) or []]
    stim = _stim_of(app)
    try:
        from ecg.core.segment_plan import user_templates
        configs = user_templates()
    except Exception as exc:
        log.debug("configurations not read: %s", exc)
        configs = []
    return ex.segmentation_name(rows, stim, configs)
