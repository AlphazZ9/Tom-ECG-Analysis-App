"""Detection preferences of the app, set in Parameters and kept between
sessions in ~/.ecg_detection.json: whether the stimulation pulses are
subtracted from the trace before detection (ecg.core.stim_subtract), on by
default (Tom, 2026-12-27)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger("ecg")

PREFS_PATH: Path = Path.home() / ".ecg_detection.json"
SUBTRACT_STIM = "subtract_stim"
DEFAULTS = {SUBTRACT_STIM: True}


def load(path: "Optional[Path]" = None) -> "dict[str, bool]":
    """The preferences; the defaults for a missing or unreadable file (an
    unreadable one is logged)."""
    p = Path(path) if path is not None else PREFS_PATH
    out = dict(DEFAULTS)
    if not p.exists():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        out.update({k: raw[k] for k in DEFAULTS if isinstance(raw.get(k), bool)})
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("Detection preferences not read (%s): defaults used", exc)
    return out


def save(prefs: "dict[str, bool]", path: "Optional[Path]" = None) -> bool:
    """Write the preferences; False (and a warning in the log) when it cannot."""
    p = Path(path) if path is not None else PREFS_PATH
    try:
        p.write_text(json.dumps({k: bool(prefs.get(k, v)) for k, v in DEFAULTS.items()}),
                     encoding="utf-8")
        return True
    except OSError as exc:
        log.warning("Detection preferences not saved (%s)", exc)
        return False
