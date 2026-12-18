"""PR / QRS beyond the Morphology tab: mean-beat landmarks, time series,
event-locked grid, artifact rows."""
import numpy as np
import pandas as pd

from ecg.core.metric_table import artifact_rows_text, intervals_artifact_rows


def _ivl():
    return pd.DataFrame({"R_peak_s": [0.2, 0.4, 1.3, 1.6, 2.5],
                         "PR_ms": [40.0, 42.0, np.nan, 36.0, 30.0],
                         "QRS_ms": [10.0, 12.0, 14.0, 14.0, 9.0],
                         "P_onset_ms": [-50.0, -52.0, np.nan, -48.0, -40.0],
                         "QRS_onset_ms": [-10.0] * 5, "QRS_offset_ms": [4.0] * 5,
                         "ensemble_n": [32, 0, 32, 0, 32]})


def test_artifact_rows_are_counted_and_named():
    assert intervals_artifact_rows(_ivl()) == 2
    assert "2 rows left out as artifacts" in artifact_rows_text(2)
    assert artifact_rows_text(0) == ""
    assert intervals_artifact_rows(_ivl().drop(columns="ensemble_n")) == 0


def test_event_locked_interval_grid_is_a_median_per_second():
    from ecg.ui.event_locked_view import interval_grid_series
    t, series = interval_grid_series(_ivl())
    np.testing.assert_allclose(t, [0.5, 1.5, 2.5])
    np.testing.assert_allclose(series["pr"], [41.0, 36.0, 30.0])
    np.testing.assert_allclose(series["qrs"], [11.0, 14.0, 9.0])
    assert interval_grid_series(None) is None


def test_mean_beat_shows_the_measured_landmarks():
    from ecg.ui.plot_controller import interval_time_series, measured_landmarks
    m = measured_landmarks(_ivl())
    assert m == {"P on": -49.0, "QRS on": -10.0, "J": 4.0}
    assert measured_landmarks(None) == {}
    ts = interval_time_series(_ivl())
    assert set(ts) == {"PR", "QRS"} and len(ts["PR"][0]) == 4
