"""ecg.io.experiments: the experiments of this computer, a name and a date
kept by the app (the registry is redirected to tmp in conftest)."""
from __future__ import annotations

import json

import pytest

from ecg.io import experiments as ex


def test_an_experiment_is_a_name_and_a_date_kept_by_the_app():
    assert ex.known() == []
    a = ex.create("Opto BNST", "2026-12-16")
    assert (a.name, a.date, a.label) == ("Opto BNST", "2026-12-16", "Opto BNST (2026-12-16)")
    b = ex.create("Chocs", "")
    assert b.label == "Chocs"
    assert [e.name for e in ex.known()] == ["Chocs", "Opto BNST"]     # last used first
    ex.remember(a)
    assert [e.name for e in ex.known()] == ["Opto BNST", "Chocs"]
    assert ex.find(" opto bnst ") == a and ex.find("Chocs") == b and ex.find("x") is None
    with pytest.raises(ValueError):
        ex.create("opto BNST", "2026-12-18")                       # already there
    with pytest.raises(ValueError):
        ex.create("  ", "2026-12-18")


def test_the_first_version_folders_are_still_read(tmp_path):
    folder = tmp_path / "2026-11-02 Opto NA"
    folder.mkdir()
    (folder / ex.INFO_FILE).write_text(json.dumps({"name": "Opto NA", "date": "2026-11-02"}))
    ex.REGISTRY_PATH.write_text(json.dumps({"folders": [str(folder), str(tmp_path / "gone")]}))
    assert ex.known() == [ex.Experiment("Opto NA", "2026-11-02")]
    ex.create("New", "2026-12-17")          # the list now holds both, by name
    assert [e.name for e in ex.known()] == ["New", "Opto NA"]
    assert "folders" not in json.loads(ex.REGISTRY_PATH.read_text())


def test_a_broken_list_is_an_empty_one():
    ex.REGISTRY_PATH.write_text("{not json")
    assert ex.known() == []
    assert ex.create("A", "2026-12-17").name == "A"
