# -*- coding: utf-8 -*-
"""
ecg.lazy_nk
-----------
neurokit2, imported when first used rather than when the app starts.

``import neurokit2`` pulls in scikit-learn and most of scipy.stats: over
half of the app's import time, for a library only the detection, the
cleaning and the HRV computations call. ``nk`` is a stand-in whose first
attribute (``nk.ecg_clean``…) imports neurokit2; ``NK_AVAILABLE`` only
looks whether it is installed. ``nk`` is None when it is not, as before.
"""
from __future__ import annotations

import importlib
import importlib.util
from typing import Any

NK_AVAILABLE = importlib.util.find_spec("neurokit2") is not None


class _LazyNeuroKit:
    """Forwards every attribute to neurokit2, imported on first use."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        return getattr(importlib.import_module("neurokit2"), name)

    def __repr__(self) -> str:
        return "<neurokit2, imported on first use>"


nk: Any = _LazyNeuroKit() if NK_AVAILABLE else None
