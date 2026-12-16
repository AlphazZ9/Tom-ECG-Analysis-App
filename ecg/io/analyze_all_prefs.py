"""What "Analyze all" includes beyond the core analysis (P1-6): the two long
or experimental steps can be left out for a quicker Analyze, and the
session can be saved once the chain ends (off by default). Kept in
~/.ecg_analyze_all.json, like the other preferences of the app; both on by
default (decision 2a of the 2026 audit: Analyze all computes everything)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger("ecg")

PREFS_PATH: Path = Path.home() / ".ecg_analyze_all.json"
OPTIONAL_STEPS = ("intervals", "breathing")
# Not a step: save the session once the chain ends (off by default).
SAVE_SESSION = "save_session"
KEYS = OPTIONAL_STEPS + (SAVE_SESSION,)
DEFAULTS = {"intervals": True, "breathing": True, SAVE_SESSION: False}


def load(path: "Optional[Path]" = None) -> "dict[str, bool]":
    """The steps' switches; the defaults for a missing or unreadable file
    (an unreadable one is logged)."""
    p = Path(path) if path is not None else PREFS_PATH
    out = dict(DEFAULTS)
    if not p.exists():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        for key in KEYS:
            if isinstance(raw.get(key), bool):
                out[key] = raw[key]
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("Analyze all preferences not read (%s): all steps included", exc)
    return out


def save(prefs: "dict[str, bool]", path: "Optional[Path]" = None) -> bool:
    """Write the switches; False (and a warning in the log) when it cannot."""
    p = Path(path) if path is not None else PREFS_PATH
    try:
        p.write_text(json.dumps({k: bool(prefs.get(k, DEFAULTS[k])) for k in KEYS}),
                     encoding="utf-8")
        return True
    except OSError as exc:
        log.warning("Analyze all preferences not saved (%s)", exc)
        return False
