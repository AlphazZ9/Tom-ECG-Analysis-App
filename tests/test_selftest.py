"""``--self-test`` (ecg/selftest.py): what the build workflow runs on every
standalone app it produces."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ecg import selftest

ROOT = Path(__file__).resolve().parents[1]


def test_report_and_exit_code_when_every_step_passes(tmp_path, capsys):
    report = tmp_path / "r.txt"
    code = selftest.run(["--self-test", "--report", str(report)],
                        steps=[("a", lambda: "fine"), ("b", lambda: "also fine")])
    assert code == 0
    text = report.read_text(encoding="utf-8")
    assert "OK    a: fine" in text and "OK    b: also fine" in text
    assert text.rstrip().endswith("SELF-TEST PASSED")


def test_a_failed_step_is_reported_and_the_others_still_run(tmp_path):
    def boom() -> str:
        raise ImportError("No module named 'scipy'")

    report = tmp_path / "r.txt"
    code = selftest.run(["--report", str(report)],
                        steps=[("libraries", boom), ("after", lambda: "ran")])
    assert code == 1
    text = report.read_text(encoding="utf-8")
    assert "FAIL  libraries: ImportError: No module named 'scipy'" in text
    assert "Traceback" in text
    assert "OK    after: ran" in text
    assert "SELF-TEST FAILED (1 step(s))" in text


def test_default_report_goes_to_the_log_folder(monkeypatch, tmp_path):
    import ecg.logging_setup as ls
    monkeypatch.setattr(ls, "log_dir", lambda: tmp_path / "logs")
    assert selftest.run([], steps=[("a", lambda: "ok")]) == 0
    assert (tmp_path / "logs" / "self_test.txt").is_file()


def test_detection_and_worker_steps():
    assert "peaks" in selftest._detection()
    assert selftest._process_pool() == "2 workers"


def test_command_line_runs_every_step(tmp_path):
    """``python -m ecg --self-test`` end to end, in a child process with an
    empty home (the app reads its settings there)."""
    import tkinter as tk
    try:
        tk.Tk().destroy()
    except tk.TclError:
        pytest.skip("no display")
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path),
               LOCALAPPDATA=str(tmp_path), PYTHONPATH=str(ROOT))
    report = tmp_path / "self_test.txt"
    out = subprocess.run([sys.executable, "-m", "ecg", "--self-test", "--report", str(report)],
                         capture_output=True, text=True, timeout=300, env=env, cwd=str(tmp_path))
    text = report.read_text(encoding="utf-8")
    assert out.returncode == 0, text + out.stderr[-2000:]
    for name, _ in selftest.STEPS:
        assert f"OK    {name}:" in text
    assert "SELF-TEST PASSED" in out.stdout
