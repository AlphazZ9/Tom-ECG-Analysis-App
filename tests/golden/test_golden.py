"""Golden master and tab smoke test: the real app, run headless in its own
process on three synthetic recordings (tests/golden/recordings.py), must
compute what tests/golden/<name>.json records -- every metric of the Excel
export, the R peaks, the epoch table and the breathing result -- and open
every tab without an exception.

A difference fails the test. When a change of results is intended, rewrite
the references with ``python tools/golden_snapshot.py --update`` and commit
the JSON diff with the change, so every result change is visible in review.

Numbers are compared with a relative tolerance of 1e-6: well below any real
change of a method, above the last-digit noise of a different BLAS or CPU.

The references are made with the shipped libraries (packaging/constraints.txt,
the versions are recorded in each JSON). Where other versions are installed
(the CI's "newest deps" job), a difference is reported in full as an expected
failure (xfail): it says what a library upgrade would change, without making
that job red until the upgrade is decided.
"""
from __future__ import annotations

import json
import math
import os
import sys

import pytest

from tests.golden.recordings import NAMES, write_all

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from tools.golden_snapshot import run_isolated  # noqa: E402

REL_TOL = 1e-6
ABS_TOL = 1e-9

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("linux") and not os.environ.get("DISPLAY"),
    reason="no display (the app needs Tk)")


def differences(ref, got, path="") -> "list[str]":
    """Every place *got* differs from *ref*, as 'path: ref -> got'."""
    if isinstance(ref, dict) and isinstance(got, dict):
        out = []
        for k in sorted(set(ref) | set(got)):
            p = f"{path}.{k}" if path else str(k)
            if k not in got:
                out.append(f"{p}: missing (was {ref[k]!r})")
            elif k not in ref:
                out.append(f"{p}: new ({got[k]!r})")
            else:
                out += differences(ref[k], got[k], p)
        return out
    if isinstance(ref, list) and isinstance(got, list):
        if len(ref) != len(got):
            return [f"{path}: {len(ref)} items -> {len(got)}"]
        return [d for i, (a, b) in enumerate(zip(ref, got)) for d in differences(a, b, f"{path}[{i}]")]
    if (isinstance(ref, float) and isinstance(got, (int, float)) and not isinstance(got, bool)):
        return [] if math.isclose(ref, got, rel_tol=REL_TOL, abs_tol=ABS_TOL) else \
            [f"{path}: {ref!r} -> {got!r}"]
    return [] if ref == got else [f"{path}: {ref!r} -> {got!r}"]


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory) -> "dict[str, dict]":
    folder = tmp_path_factory.mktemp("golden")
    paths = write_all(str(folder))
    # Under pytest-timeout (the CI), each run gets its share of the test's
    # time and, past it, reports the stack of its threads -- a hang then
    # says where instead of the job being cancelled without a trace.
    limit = float(os.environ.get("PYTEST_TIMEOUT") or 0)
    watchdog = max(limit / len(paths) - 20, 60) if limit else 0.0
    return {name: run_isolated(path, str(folder / f"{name}.json"), tabs=True, watchdog=watchdog)
            for name, path in sorted(paths.items())}


@pytest.mark.parametrize("name", NAMES)
def test_the_app_computes_the_recorded_results(snapshots, name):
    with open(os.path.join(HERE, f"{name}.json"), encoding="utf-8") as fh:
        ref = json.load(fh)
    skip = ("errors", "tabs", "timings", "versions", "analyze_all")
    got = {k: v for k, v in snapshots[name].items() if k not in skip}
    diff = differences({k: v for k, v in ref.items() if k not in skip}, got)
    shipped, here = ref.get("versions", {}), snapshots[name].get("versions", {})
    if diff and shipped != here:
        # Not the shipped libraries (the "newest deps" job): the differences
        # are reported in full, as an expected failure, not hidden.
        moved = {k: f"{shipped.get(k)} -> {here.get(k)}" for k in here if shipped.get(k) != here[k]}
        pytest.xfail(f"libraries differ from the references ({moved}); {len(diff)} result(s) "
                     "differ:\n" + "\n".join(diff[:60]))
    assert not diff, (f"{len(diff)} result(s) changed for {name} -- if intended, run "
                      "`python tools/golden_snapshot.py --update`:\n" + "\n".join(diff[:60]))


@pytest.mark.parametrize("name", NAMES)
def test_every_step_and_every_tab_runs_without_an_error(snapshots, name):
    snap = snapshots[name]
    assert snap["errors"] == []
    assert len(snap["tabs"]) >= 9
    states = {k.split(".")[0]: v["state"] for k, v in snap["metrics"].items()
              if k.endswith(".status")}
    for module in ("core", "frequency", "nonlinear", "intervals", "epochs", "autonomic",
                   "events"):
        assert states[module] == "up to date", (module, states[module])
    # One click on Analyze all computed every step (ecg.ui.pipeline).
    assert snap["analyze_all"] == {k: "done" for k in (
        "core", "epochs", "autonomic", "intervals", "events", "breathing")}


def test_differences_reports_what_changed():
    ref = {"a": 1.0, "b": {"c": "x"}, "d": 3}
    assert differences(ref, {"a": 1.0 + 1e-9, "b": {"c": "x"}, "d": 3}) == []
    assert differences(ref, {"a": 1.01, "b": {"c": "y"}, "e": 1}) == [
        "a: 1.0 -> 1.01", "b.c: 'x' -> 'y'", "d: missing (was 3)", "e: new (1)"]
