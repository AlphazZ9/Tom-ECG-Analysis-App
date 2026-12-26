"""
AnalysisController logic that needs no Tk window (a stub app stands in for
ECGApp): the QTc formula in effect is app state, so it survives a UI rebuild
and is what the exports/session record; the RR-exclusion note carried by the
final status of the Analyze chain.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecg.core.analysis import compute_qtc
from ecg.core.models import QTC_FORMULA_LABELS
from ecg.ui.analysis_controller import AnalysisController
from ecg.ui.state import AnalysisState


class _Combo:
    def __init__(self, value: str) -> None:
        self.value = value

    def get(self) -> str:
        return self.value

    def set(self, value: str) -> None:
        self.value = value


def _stub_app(results=None, combo_label=QTC_FORMULA_LABELS["mitchell"]):
    statuses = []
    app = SimpleNamespace(
        analysis=AnalysisState(results=results),
        cb_qtc_formula=_Combo(combo_label),
        _plot_intervals=lambda r: None,
        _plot_table_views=lambda r: None,
        _set_status=lambda text, color=None: statuses.append((text, color)),
    )
    return app, statuses


def _intervals():
    # Standard-definition frame (QRS_onset_ms): RR_ms is the preceding RR.
    return pd.DataFrame({"QT_ms": [50.0, 52.0], "RR_ms": [120.0, 118.0],
                         "QRS_onset_ms": [-8.0, -8.0]})


def test_qtc_formula_comes_from_app_state_not_the_widget():
    app, _ = _stub_app(combo_label=QTC_FORMULA_LABELS["mitchell"])
    app.analysis.qtc_formula = "bazett"
    ctrl = AnalysisController(app)
    # A rebuilt combobox shows its default; the formula in effect is kept.
    assert ctrl.qtc_formula() == "bazett"


def test_selector_change_updates_state_and_recomputes_qtc():
    app, statuses = _stub_app(results={"intervals": _intervals()})
    ctrl = AnalysisController(app)

    label = QTC_FORMULA_LABELS["fridericia"]
    app.cb_qtc_formula.set(label)
    ctrl.on_qtc_formula_change(label)

    assert app.analysis.qtc_formula == "fridericia"
    np.testing.assert_allclose(
        app.analysis.results["intervals"]["QTc_ms"],
        compute_qtc(np.array([50.0, 52.0]), np.array([120.0, 118.0]), "fridericia"))
    assert label in statuses[-1][0]


def test_a_new_analysis_starts_with_no_qtc_correction():
    # The mouse QT–RR relation does not support a correction (Roussel et al.
    # 2016), so a fresh run reports the raw QT and leaves QTc empty.
    assert AnalysisState().qtc_formula == "none"
    app, _ = _stub_app(results={"intervals": _intervals()})
    app.analysis.qtc_formula = "none"
    assert AnalysisController(app).qtc_formula() == "none"


def test_choosing_none_clears_the_qtc_column_and_says_so():
    app, statuses = _stub_app(results={"intervals": _intervals()})
    ctrl = AnalysisController(app)
    ctrl.on_qtc_formula_change(QTC_FORMULA_LABELS["bazett"])
    assert app.analysis.results["intervals"]["QTc_ms"].notna().all()

    ctrl.on_qtc_formula_change(QTC_FORMULA_LABELS["none"])

    assert app.analysis.qtc_formula == "none"
    assert app.analysis.results["intervals"]["QTc_ms"].isna().all()
    # The QT it corrected is untouched -- that is what is reported.
    np.testing.assert_allclose(app.analysis.results["intervals"]["QT_ms"], [50.0, 52.0])
    assert "raw QT" in statuses[-1][0] and "recomputed" not in statuses[-1][0]


def test_selector_change_before_any_interval_is_still_remembered():
    app, _ = _stub_app(results=None)
    ctrl = AnalysisController(app)
    ctrl.on_qtc_formula_change(QTC_FORMULA_LABELS["bazett"])
    assert ctrl.qtc_formula() == "bazett"


@pytest.mark.parametrize("hr, expected", [
    ({"n_excluded": 0}, ""),
    ({"n_excluded": 1, "n_too_long": 1, "rr_min_ms": 66.7, "rr_max_ms": 333.3},
     "  |  1 RR excluded (outside 67–333 ms)"),
    ({"n_excluded": 2, "n_spanning_removed": 2}, "  |  2 RR excluded (spanning removed or missed beats)"),
])
def test_exclusion_status_note(hr, expected):
    app, _ = _stub_app(results={"hr": hr})
    assert AnalysisController(app).exclusion_status_note() == expected


def test_exclusion_status_note_without_results():
    app, _ = _stub_app(results=None)
    assert AnalysisController(app).exclusion_status_note() == ""


# ── Slow rhythm beyond Max RR: offer a wider Max RR before Analyze ─────────

class _Entry:
    def __init__(self, value: str) -> None:
        self.value = value

    def get(self) -> str:
        return self.value

    def configure(self, **kw) -> None:
        pass

    def delete(self, a, b) -> None:
        self.value = ""

    def insert(self, i, text: str) -> None:
        self.value = text


def _brady_app(max_rr="333.3"):
    rr = [120] * 100 + [600] * 20 + [120] * 100
    peaks = np.concatenate(([0], np.cumsum(rr))).astype(int) * 2   # fs 2000
    statuses = []
    app = SimpleNamespace(
        analysis=AnalysisState(),
        detection=SimpleNamespace(rpeaks_ok=peaks),
        signal=SimpleNamespace(fs=2000.0),
        ent_minrr=_Entry("66.7"),
        ent_maxrr=_Entry(max_rr),
        _generation=1,
        _safe_float=lambda w, d: float(w.get()) if w is not None else d,
        _set_status=lambda text, color=None: statuses.append((text, color)),
    )
    return app, statuses


def test_slow_rhythm_yes_widens_max_rr(monkeypatch):
    import ecg.ui.analysis_controller as ac
    asked = []
    monkeypatch.setattr(ac.messagebox, "askyesno",
                        lambda title, msg, **kw: asked.append(msg) or True)
    app, statuses = _brady_app()
    ctrl = AnalysisController(app)
    assert ctrl.offer_max_rr_for_slow_rhythm() is True
    assert float(app.ent_maxrr.get()) >= 600
    assert "EXCLUDED" in asked[0]
    # Now kept: no second question.
    assert ctrl.offer_max_rr_for_slow_rhythm() is False
    assert len(asked) == 1


def test_slow_rhythm_no_is_remembered(monkeypatch):
    import ecg.ui.analysis_controller as ac
    asked = []
    monkeypatch.setattr(ac.messagebox, "askyesno",
                        lambda title, msg, **kw: asked.append(msg) or False)
    app, _ = _brady_app()
    ctrl = AnalysisController(app)
    assert ctrl.offer_max_rr_for_slow_rhythm() is False
    assert ctrl.offer_max_rr_for_slow_rhythm() is False
    assert len(asked) == 1
    assert app.ent_maxrr.get() == "333.3"


def test_no_question_without_slow_rhythm(monkeypatch):
    import ecg.ui.analysis_controller as ac
    monkeypatch.setattr(ac.messagebox, "askyesno",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked")))
    app, _ = _brady_app(max_rr="1000")
    assert AnalysisController(app).offer_max_rr_for_slow_rhythm() is False
