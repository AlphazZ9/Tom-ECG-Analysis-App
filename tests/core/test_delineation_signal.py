"""filtering.delineation_signal: the landmarks are measured on a signal that
keeps the waves' shape, whatever filters the R peaks were found with."""
import numpy as np

from ecg.core.filtering import delineation_signal, normalize


def _raw(fs=2000.0, n=20000):
    t = np.arange(n) / fs
    x = 0.2 * np.sin(2 * np.pi * 0.3 * t)          # baseline wander
    rp = np.arange(200, n - 200, 300)
    for r in rp:
        x[r - 4:r + 5] += np.hanning(9) * 5.0       # narrow R
    return x, rp, fs


def test_unfiltered_detection_signal_is_used_as_it_is():
    raw, rp, fs = _raw()
    flt = normalize(raw)
    sig, text = delineation_signal(raw, flt, fs, True, rp)
    assert sig is flt and "unfiltered" in text


def test_filtered_detection_gives_the_raw_waves_back():
    raw, rp, fs = _raw()
    # A smoothing detection filter (as NeuroKit's 20 ms moving average).
    smooth = np.convolve(raw, np.ones(40) / 40, mode="same")
    sig, text = delineation_signal(raw, normalize(smooth), fs, False, rp)
    assert "raw signal" in text
    # The R keeps its width (9 samples), not the smoothed 40.
    r = rp[10]
    above = np.sum(sig[r - 30:r + 30] > 0.5 * sig[r])
    assert above <= 6
    # And the baseline wander is gone.
    assert abs(np.median(sig[rp[5] + 100:rp[5] + 200])) < 0.1


def test_polarity_follows_the_detection_signal():
    raw, rp, fs = _raw()
    sig, _ = delineation_signal(raw, -normalize(raw), fs, False, rp)
    assert np.median(sig[rp]) < 0
