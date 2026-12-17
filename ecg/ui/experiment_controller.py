"""The recording's experiment in the app (ecg.io.experiments): asked when a
recording is opened (the experiments of this computer offered again, a new
one, or none), shown in the header (click it to change). The experiment is
the recording's Project (Recording sheet), which the session keeps: a
restored session brings its experiment back without asking, and the Group
tab's From an experiment… builds the group from its saved sessions.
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
        app._set_status("No experiment: an isolated recording", theme.MUTED)
    else:
        app._set_status(f"Experiment: {exp.label} — Save Session to count this recording "
                        "in it (Group tab → From an experiment…)", theme.GREEN)


def ask(app: Any) -> None:
    """The experiment dialog for the recording open."""
    from ecg.ui.experiment_dialog import ExperimentDialog
    fp = getattr(app.signal, "filepath", None) or ""
    ent = getattr(app, "ent_project_name", None)
    cur = ent.get().strip() if ent is not None else ""
    app._experiment_dialog = ExperimentDialog(
        app, os.path.basename(fp) or "No recording open", cur,
        on_choose=lambda exp: set_experiment(app, exp),
        on_rename=lambda old, new: renamed(app, old, new))


def renamed(app: Any, old: str, new: str) -> None:
    """Experiment *old* is now *new* (its saved sessions already follow):
    the recording open follows too, without counting as an edit."""
    ent = getattr(app, "ent_project_name", None)
    if ent is None or ent.get().strip().casefold() != old.strip().casefold():
        return
    from ecg.ui import unsaved
    was_unsaved = unsaved.has_unsaved_work(app)
    ent.delete(0, "end")
    ent.insert(0, new)
    on_change = getattr(app, "_on_project_name_change", None)
    if callable(on_change):
        on_change()
    if not was_unsaved:
        unsaved.mark_saved(app)               # its session file says *new* already


def should_ask(app: Any, path: str) -> bool:
    """True when opening *path* will ask for its experiment (not yet asked
    for this file)."""
    return getattr(app, "_experiment_asked_for", None) != path


def chosen_at_open(app: Any, path: str, choice: str) -> None:
    """The experiment chosen in the channel window (ecg.ui.channel_dialog):
    an experiment's name, EXP_NONE or EXP_NEW. Applied by after_open once the
    file is loaded, unless its saved session names one."""
    app._experiment_choice_at_open = (path, choice)


def after_open(app: Any, project: "Optional[str]" = None) -> None:
    """A recording was opened (*project*: the one its restored session holds).
    Its experiment, when the session names a known one; else asked, once per
    file (not again when another channel of it is loaded)."""
    fp = getattr(app.signal, "filepath", None)
    if not fp:
        return
    on_change = getattr(app, "_on_project_name_change", None)
    if callable(on_change):
        on_change()                           # "No experiment" until one is chosen
    exp = ex.find(project) if project else None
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
    pending = getattr(app, "_experiment_choice_at_open", None)
    app._experiment_choice_at_open = None
    if pending is not None and pending[0] == fp:
        from ecg.ui.channel_dialog import EXP_NEW, EXP_NONE
        choice = pending[1]
        if choice == EXP_NONE:
            set_experiment(app, None)
            return
        if choice != EXP_NEW:
            exp = ex.find(choice)
            if exp is not None:
                set_experiment(app, exp)
                return
    app.after(50, lambda: ask(app) if getattr(app.signal, "filepath", None) == fp else None)
