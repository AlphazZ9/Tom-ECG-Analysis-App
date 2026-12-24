"""The detectors and the HRV give what tests/reliability/reference.json
records, on synthetic signals whose beats are known.

The reference describes the app as it is, defects included: it is a snapshot,
not a target (the targets are in test_known_defects.py). Any result that
moves fails here, better or worse. When the change is intended, put the table
of ``python -m tools.reliability_benchmark --compare`` in
docs/audit/JOURNAL_FIABILITE.md, then run it with ``--update``.

With other libraries than the shipped ones a difference is an expected
failure, as in tests/golden.
"""
from __future__ import annotations

import json

import pytest

from tests.reliability.signals import SCENARIOS
from tools import reliability_benchmark as rb
from tools.golden_snapshot import library_versions

REF = json.loads(rb.REFERENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ml_model():
    return rb.synthetic_ml_model()


def _check(got: dict) -> None:
    diff = rb.differences(REF, {"detection": {}, "hrv": {}, **got})
    if diff and library_versions() != REF["versions"]:
        pytest.xfail(f"libraries differ from the reference's: {diff}")
    assert not diff, "results moved (section, case, metric, before, after):\n" + "\n".join(
        map(str, diff))


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_detection_gives_the_recorded_scores(sc, ml_model):
    _check({"detection": {sc.name: {m: rb.run_scenario(sc, m, ml_model) for m in rb.METHODS}}})


def test_hrv_gives_the_recorded_values():
    _check({"hrv": rb.hrv_cases()})


def test_the_report_is_the_references():
    assert rb.REPORT.read_text(encoding="utf-8") == rb.report_markdown(REF)
