"""Experiments: the experiments of this computer (a name and a date), kept
by the app and offered again each time a recording is opened.

The experiment of a recording is its *Project* (Recording sheet), which its
session keeps: the saved sessions so say which recordings make up which
experiment, and the Group tab's From an experiment… builds the group
comparison from them. The app writes no file of its own here: the results
are saved from each tab, where you choose.

The list is ~/.ecg_experiments.json ({"experiments": [{"name", "date"}]},
the last used first). The first version kept experiment folders instead
({"folders": [...]}, each with an experiment.json): those are still read.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

log = logging.getLogger("ecg")

REGISTRY_PATH: Path = Path.home() / ".ecg_experiments.json"
INFO_FILE = "experiment.json"         # in a folder of the first version


@dataclass(frozen=True)
class Experiment:
    name: str
    date: str            # YYYY-MM-DD, or "" when not given

    @property
    def label(self) -> str:
        return f"{self.name} ({self.date})" if self.date else self.name


def today() -> str:
    return date.today().isoformat()


def _read_registry(path: "Optional[Path]" = None) -> dict:
    p = Path(path) if path is not None else REGISTRY_PATH
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.warning("experiments list not read (%s)", exc)
        return {}


def _write_registry(d: dict, path: "Optional[Path]" = None) -> bool:
    """False (logged) when the list could not be written."""
    p = Path(path) if path is not None else REGISTRY_PATH
    try:
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")
        return True
    except OSError as exc:
        log.warning("experiments list not saved (%s)", exc)
        return False


def _of_folder(folder: str) -> "Optional[Experiment]":
    """The experiment of a first-version folder (its experiment.json)."""
    try:
        d = json.loads((Path(folder) / INFO_FILE).read_text(encoding="utf-8"))
        name = str(d.get("name") or "").strip()
        return Experiment(name, str(d.get("date") or "")) if name else None
    except (OSError, ValueError, AttributeError):
        return None


def _same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def known(path: "Optional[Path]" = None) -> "list[Experiment]":
    """The experiments of this computer, the last used first."""
    d = _read_registry(path)
    out: "list[Experiment]" = []

    def add(exp: "Optional[Experiment]") -> None:
        if exp is not None and exp.name and not any(_same(e.name, exp.name) for e in out):
            out.append(exp)
    for e in d.get("experiments", []):
        if isinstance(e, dict):
            add(Experiment(str(e.get("name") or "").strip(), str(e.get("date") or "")))
    for folder in d.get("folders", []):
        add(_of_folder(str(folder)))
    return out


def remember(exp: Experiment, path: "Optional[Path]" = None) -> None:
    """Put *exp* first in the list (the last used)."""
    d = _read_registry(path)
    others = [{"name": e.name, "date": e.date} for e in known(path)
              if not _same(e.name, exp.name)]
    d["experiments"] = [{"name": exp.name, "date": exp.date}] + others
    d.pop("folders", None)                # now in "experiments"
    _write_registry(d, path)


def create(name: str, day: str, path: "Optional[Path]" = None) -> Experiment:
    """A new experiment, first in the list. ValueError without a name or
    when one of that name exists."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("Give the experiment a name.")
    if any(_same(e.name, name) for e in known(path)):
        raise ValueError(f"The experiment “{name}” already exists: pick it in the list.")
    exp = Experiment(name, str(day or "").strip())
    remember(exp, path)
    return exp


def _store(exps: "list[Experiment]", path: "Optional[Path]" = None) -> bool:
    d = _read_registry(path)
    d["experiments"] = [{"name": e.name, "date": e.date} for e in exps]
    d.pop("folders", None)
    return _write_registry(d, path)


def rename(old: str, name: str, day: "Optional[str]" = None,
           path: "Optional[Path]" = None) -> Experiment:
    """Experiment *old* renamed *name* (and dated *day* when given), at its
    place in the list; its saved recordings follow: the registry and each
    session's Project. ValueError without a name, when *old* is not in the
    list, or when another experiment is called *name*."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("Give the experiment a name.")
    exps = known(path)
    i = next((k for k, e in enumerate(exps) if _same(e.name, old)), None)
    if i is None:
        raise ValueError(f"No experiment “{old}”.")
    if any(_same(e.name, name) for k, e in enumerate(exps) if k != i):
        raise ValueError(f"The experiment “{name}” already exists.")
    was = exps[i]
    if not _same(was.name, name) and recordings_of(name):
        # A deleted experiment's recordings still carry that name: renaming
        # onto it would merge the two groups of mice.
        raise ValueError(f"Saved recordings already belong to “{name}” (an experiment "
                         "taken out of the list): choose another name, or create "
                         f"“{name}” again to find them.")
    new = Experiment(name, was.date if day is None else str(day).strip())
    exps[i] = new
    if not _store(exps, path):
        raise OSError("The list of experiments could not be saved: nothing was renamed.")
    if was.name != new.name:
        _rename_recordings(was.name, new.name)
    return new


def _rename_recordings(old: str, new: str) -> int:
    """The saved recordings of *old* put in *new* (registry and sessions)."""
    from ecg.io import db
    from ecg.io.session import set_project_in_session_file
    n = 0
    for sp in db.rename_project(old, new):
        n += bool(set_project_in_session_file(sp, old, new))
    return n


def delete(name: str, path: "Optional[Path]" = None) -> bool:
    """Experiment *name* taken out of the list. Its recordings keep their
    sessions and their Project (nothing is deleted): pick or create the
    experiment again to find them. True when it was in the list."""
    exps = known(path)
    keep = [e for e in exps if not _same(e.name, name)]
    if len(keep) == len(exps):
        return False
    _store(keep, path)
    return True


def recordings_of(name: str) -> int:
    """How many saved recordings belong to experiment *name*."""
    from ecg.io import db
    key = str(name or "").strip().casefold()
    return sum(len(db.project_recordings(p)) for p in db.project_names()
               if p.strip().casefold() == key)


def find(name: str, path: "Optional[Path]" = None) -> "Optional[Experiment]":
    """The known experiment called *name* (the recording's Project)."""
    name = str(name or "").strip()
    if not name:
        return None
    for exp in known(path):
        if _same(exp.name, name):
            return exp
    return None
