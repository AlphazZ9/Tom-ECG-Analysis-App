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


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    """A throw-away registry and session folder (never the user's profile)."""
    from ecg.io import db
    from ecg.io import session as sess
    d = tmp_path / "sessions"
    monkeypatch.setattr(db, "SESSION_DIR", d)
    monkeypatch.setattr(db, "_DB_PATH", d / "ecg_registry.db")
    monkeypatch.setattr(db, "_schema_ready", False)
    monkeypatch.setattr(db, "_schema_retry_at", 0.0)
    monkeypatch.setattr(sess, "SESSION_DIR", d)
    return d


def _saved(tmp_path, name, project):
    from ecg.io import db
    from ecg.io.session import _file_fingerprint, save_session
    fp = tmp_path / name
    fp.write_bytes(b"ecg")
    sp = save_session(str(fp), {"recording_fields": {"subject": name, "project_name": project},
                                "notes": "kept"})
    db.upsert_recording(str(fp), _file_fingerprint(str(fp)), str(sp), project_name=project)
    return str(fp)


def test_rename_an_experiment_its_recordings_follow(tmp_path, sessions):
    from ecg.io import db
    from ecg.io.session import load_session
    ex.create("Opto", "2026-12-16")
    ex.create("Chocs", "2026-12-17")
    a = _saved(tmp_path, "a.smr", "Opto")
    b = _saved(tmp_path, "b.smr", "opto ")          # same experiment, typed otherwise
    c = _saved(tmp_path, "c.smr", "Chocs")
    assert ex.recordings_of("Opto") == 2
    new = ex.rename("Opto", "Opto BNST", "2026-12-15")
    assert new == ex.Experiment("Opto BNST", "2026-12-15")
    assert [e.name for e in ex.known()] == ["Chocs", "Opto BNST"]      # its place kept
    assert db.project_names() and set(db.project_names()) == {"Opto BNST", "Chocs"}
    assert ex.recordings_of("Opto BNST") == 2 and ex.recordings_of("Opto") == 0
    for fp, project in ((a, "Opto BNST"), (b, "Opto BNST"), (c, "Chocs")):
        state = load_session(fp)                    # still a valid session
        assert state["recording_fields"]["project_name"] == project
        assert state["notes"] == "kept"
    with pytest.raises(ValueError):
        ex.rename("Opto BNST", "chocs")             # taken
    with pytest.raises(ValueError):
        ex.rename("Nope", "X")
    with pytest.raises(ValueError):
        ex.rename("Chocs", " ")
    assert ex.rename("Chocs", "Chocs", "2026-12-18").date == "2026-12-18"   # date only


def test_delete_takes_it_out_of_the_list_only(tmp_path, sessions):
    from ecg.io.session import load_session
    ex.create("Opto", "2026-12-16")
    ex.create("Pilot", "")
    a = _saved(tmp_path, "a.smr", "Opto")
    assert ex.delete("opto") is True
    assert [e.name for e in ex.known()] == ["Pilot"]
    assert ex.delete("Opto") is False
    assert load_session(a)["recording_fields"]["project_name"] == "Opto"   # kept
    assert ex.recordings_of("Opto") == 1
    assert ex.create("Opto", "2026-12-16").name == "Opto"                  # back again


def test_the_recording_open_follows_a_rename(monkeypatch):
    from types import SimpleNamespace

    from ecg.ui import experiment_controller as ec
    from ecg.ui import unsaved
    text = ["Opto"]
    ent = SimpleNamespace(get=lambda: text[0], delete=lambda *a: text.__setitem__(0, ""),
                          insert=lambda _i, s: text.__setitem__(0, text[0] + s))
    calls: "list" = []
    app = SimpleNamespace(ent_project_name=ent,
                          _on_project_name_change=lambda: calls.append("header"))
    monkeypatch.setattr(unsaved, "has_unsaved_work", lambda a: False)
    monkeypatch.setattr(unsaved, "mark_saved", lambda a: calls.append("saved"))
    ec.renamed(app, "Pilot", "X")                  # another experiment: untouched
    assert text == ["Opto"] and calls == []
    ec.renamed(app, "opto", "Opto BNST")
    assert text == ["Opto BNST"] and calls == ["header", "saved"]


def test_rename_refuses_a_name_saved_recordings_hold(tmp_path, sessions):
    ex.create("Opto", "2026-12-16")
    ex.create("Old", "")
    _saved(tmp_path, "a.smr", "Old")
    _saved(tmp_path, "b.smr", "Opto")
    ex.delete("Old")                                  # its recording keeps "Old"
    with pytest.raises(ValueError, match="already belong"):
        ex.rename("Opto", "old")
    assert ex.recordings_of("Opto") == 1 and ex.recordings_of("Old") == 1
    assert ex.rename("Opto", "OPTO").name == "OPTO"     # its own name: fine


def test_rename_stops_when_the_list_cannot_be_saved(tmp_path, sessions, monkeypatch):
    ex.create("Opto", "2026-12-16")
    _saved(tmp_path, "a.smr", "Opto")
    monkeypatch.setattr(ex, "_write_registry", lambda d, path=None: False)
    with pytest.raises(OSError):
        ex.rename("Opto", "Opto BNST")
    assert ex.recordings_of("Opto") == 1                # recordings untouched
