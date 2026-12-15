"""How the channel is chosen when a file opens: asked each time (default), or
the channel that looks most like an ECG opened directly (it can still be
changed with Choose... beside Channel). Kept in ~/.ecg_channel_choice.json,
like the other preferences of the app."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger("ecg")

PREFS_PATH: Path = Path.home() / ".ecg_channel_choice.json"
DEFAULTS = {"open_most_ecg_like": False}


def load(path: "Optional[Path]" = None) -> "dict[str, bool]":
    """The preferences; the defaults for a missing or unreadable file."""
    p = Path(path) if path is not None else PREFS_PATH
    out = dict(DEFAULTS)
    if not p.exists():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        for key in DEFAULTS:
            if isinstance(raw.get(key), bool):
                out[key] = raw[key]
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("Channel choice preferences not read (%s): asked each time", exc)
    return out


def open_most_ecg_like() -> bool:
    return load()["open_most_ecg_like"]


def save(prefs: "dict[str, bool]", path: "Optional[Path]" = None) -> bool:
    """Write the preferences; False (and a warning in the log) when it cannot."""
    p = Path(path) if path is not None else PREFS_PATH
    try:
        p.write_text(json.dumps({k: bool(prefs.get(k, v)) for k, v in DEFAULTS.items()}),
                     encoding="utf-8")
        return True
    except OSError as exc:
        log.warning("Channel choice preferences not saved (%s)", exc)
        return False
