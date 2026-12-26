"""A recording moved, renamed or copied keeps its saved session
(ecg.io.session.find_moved_session); another recording never gets it."""
from __future__ import annotations

import json
import os
import shutil

import pytest

from ecg.io import db, session


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    d = tmp_path / "sessions"
    d.mkdir()
    monkeypatch.setattr(session, "SESSION_DIR", d)
    monkeypatch.setattr(db, "SESSION_DIR", d)
    monkeypatch.setattr(db, "_DB_PATH", d / "ecg_registry.db")
    monkeypatch.setattr(db, "_schema_ready", False)
    monkeypatch.setattr(db, "_schema_retry_at", 0.0)
    return d


def _recording(path, content=b"signal" * 1000):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return str(path)


def _save_as_before(path, state):
    """A session of 6.6.0 and earlier: no identity, a registry row."""
    sp = session.save_session(path, state)
    payload = json.loads(sp.read_text(encoding="utf-8"))
    del payload["recording"]
    sp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    assert db.upsert_recording(filepath=path, fingerprint=session._file_fingerprint(path),
                               session_path=str(sp), stats={}) is not False
    return sp


def _move(old, new):
    new.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(old, new)
    return str(new)


@pytest.mark.parametrize("save", [session.save_session, _save_as_before])
@pytest.mark.parametrize("target", ["Expériences/298M/1146.smr", "old/1146 F.smr"])
def test_a_moved_or_renamed_recording_keeps_its_session(tmp_path, sessions, save, target):
    old = _recording(tmp_path / "old" / "1146.smr")
    save(old, {"n_beats": 7})
    new = _move(old, tmp_path / target)
    assert session.session_exists(new)
    assert session.load_session(new) == {"n_beats": 7, "moved_from": old}
    session.save_session(new, {"n_beats": 8})
    assert session.load_session(new) == {"n_beats": 8}


def test_a_copy_with_another_date_is_recognised_by_its_content(tmp_path, sessions):
    old = _recording(tmp_path / "a" / "x.mat")
    session.save_session(old, {"n_beats": 7})
    new = _move(old, tmp_path / "b" / "x.mat")
    os.utime(new, (1, 1))
    assert session.load_session(new)["moved_from"] == old


@pytest.mark.parametrize("save", [session.save_session, _save_as_before])
def test_another_recording_of_the_same_name_does_not_get_the_session(tmp_path, sessions, save):
    save(_recording(tmp_path / "a" / "x.mat"), {"n_beats": 7})
    same_size = _recording(tmp_path / "b" / "x.mat", b"SIGNAL" * 1000)
    other_size = _recording(tmp_path / "c" / "x.mat", b"other")
    for path in (same_size, other_size):
        os.utime(path, (1, 1))
        assert session.load_session(path) is None
        assert not session.session_exists(path)


def test_the_latest_of_several_sessions_is_taken(tmp_path, sessions):
    path = _recording(tmp_path / "a" / "x.mat")
    for i, place in enumerate(("b", "c", "d")):
        session.save_session(path, {"n_beats": i})
        path = _move(path, tmp_path / place / "x.mat")
    assert session.load_session(path)["n_beats"] == 2


def test_clearing_a_moved_session_does_not_bring_it_back(tmp_path, sessions):
    old = _recording(tmp_path / "a" / "x.mat")
    session.save_session(old, {"n_beats": 7})
    new = _move(old, tmp_path / "b" / "x.mat")
    session.save_session(new, {"n_beats": 8})
    assert session.delete_session(new)
    assert session.load_session(new) is None


def test_clearing_a_copy_keeps_the_session_of_the_original(tmp_path, sessions):
    old = _recording(tmp_path / "a" / "x.mat")
    session.save_session(old, {"n_beats": 7})
    copy = str(tmp_path / "x.mat")
    shutil.copy2(old, copy)
    assert not session.delete_session(copy)
    assert session.load_session(old) == {"n_beats": 7}


def test_no_registry_is_created_by_looking(tmp_path, sessions):
    assert session.load_session(_recording(tmp_path / "x.mat")) is None
    assert not db._DB_PATH.exists()
