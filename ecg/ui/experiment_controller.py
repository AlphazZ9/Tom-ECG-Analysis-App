"""The recording's experiment in the app (ecg.io.experiments): asked when a
recording is opened, shown in the header (click it to change), and its
files written each time the session is saved:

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
        app._set_status("No experiment: an isolated recording (Save Session keeps its "
                        "session only)", theme.MUTED)
    else:
        app._set_status(f"Experiment: {exp.label} — its files are updated at each Save "
                        "Session", theme.GREEN)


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


def write_files(app: Any) -> "list[str]":
    """The experiment's files for the recording open (after Save Session).
    Returns the files written; nothing without an experiment. A file that
    cannot be written (open in Excel...) is named in the status line."""
    exp = current(app)
    if exp is None or getattr(app.signal, "filepath", None) is None:
        return []
    from ecg.io.safe_write import replacing
    from ecg.ui import theme
    written: "list[str]" = []
    failed: "list[str]" = []
    subject, sex, filepath, lines = app._group_lines_of_open_recording()
    stem = exp.mouse_stem(subject, sex, filepath)
    if app.analysis.results is not None:
        mdir = exp.mouse_dir(subject, sex, filepath)
        mdir.mkdir(parents=True, exist_ok=True)
        xlsx = mdir / f"{stem}.xlsx"
        pzfx = mdir / f"{stem}.pzfx"
        try:
            with replacing(str(xlsx)) as tmp:
                app.export_ctrl.write_excel(tmp)
            written.append(str(xlsx))
        except Exception as exc:
            log.warning("experiment: %s not written: %s", xlsx, exc)
            failed.append(xlsx.name)
        try:
            with replacing(str(pzfx)) as tmp:
                app.export_ctrl.write_prism(tmp, subject or stem)
            written.append(str(pzfx))
        except Exception as exc:
            log.warning("experiment: %s not written: %s", pzfx, exc)
            failed.append(pzfx.name)
    comparison = getattr(app, "_current_comparison", lambda: None)()
    seg_name = None
    if comparison is not None:
        seg_name = segmentation_of(app, comparison)
        w, f = _write_mouse_segments(app, exp, subject, sex, filepath, comparison, seg_name)
        written += w
        failed += f
    try:
        written += ex.write_tables(exp, subject, sex, filepath, lines, seg_name)
    except Exception as exc:
        log.warning("experiment: group files not written: %s", exc)
        failed.append("group / segments (close them in Excel)")
    names = ", ".join(os.path.relpath(p, exp.folder) for p in written)
    if failed:
        app._set_status(f"Session saved — experiment {exp.name}: not written: "
                        f"{', '.join(failed)}" + (f"; written: {names}" if names else ""),
                        theme.ORANGE)
    elif written:
        app._set_status(f"Session saved — experiment {exp.name}: {names}", theme.GREEN)
    return written


def _write_mouse_segments(app: Any, exp: "ex.Experiment", subject: str, sex: str,
                          filepath: str, comparison: Any, seg_name: str
                          ) -> "tuple[list[str], list[str]]":
    """The mouse's Compare segments result in its folder, one file per
    segmentation (Excel and Prism, as the tab's Export buttons write them)."""
    from datetime import datetime

    from ecg.io.safe_write import replacing
    from ecg.io.segment_export import write_pzfx, write_xlsx
    written: "list[str]" = []
    failed: "list[str]" = []
    mdir = exp.mouse_dir(subject, sex, filepath)
    mdir.mkdir(parents=True, exist_ok=True)
    rows = [(c.get("label", ""), c.get("t_lo", 0.0), c.get("t_hi", 0.0))
            for c in getattr(comparison, "segs", None) or []]
    tag = ex.comparison_tag(rows, _stim_of(app))
    stem = exp.mouse_segments_stem(subject, sex, filepath,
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
            log.warning("experiment: %s not written: %s", path, exc)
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
