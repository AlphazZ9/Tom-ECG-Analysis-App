"""
ecg.io.session
──────────────
Session save / load — persists filter params, peak edits, and analysis
results to a per-file JSON sidecar so work survives restarts.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from ecg.core.models import SESSION_DIR, SESSION_SUFFIX, SESSION_VERSION

log = logging.getLogger("ecg")

class _SessionEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy/pandas types in session state.

    - numpy scalars  → Python float/int
    - numpy arrays   → {"__ndarray__": true, "data": [...], "dtype": "..."}
    - pandas DataFrames are pre-serialised by _serialise_results before reaching
      the encoder, so they arrive as plain dicts and need no special handling.
    - Python sets    → {"__set__": true, "data": [...]}
    """
    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return {"__ndarray__": True, "data": o.tolist(), "dtype": str(o.dtype)}
        if isinstance(o, set):
            return {"__set__": True, "data": sorted(o)}
        return super().default(o)


def _session_decode_hook(d: dict) -> Any:
    """object_hook for json.load — reconstructs ndarray and set sentinels."""
    if d.get("__ndarray__"):
        return np.array(d["data"], dtype=d.get("dtype", "float64"))
    if d.get("__set__"):
        return set(d["data"])
    return d


def _file_fingerprint(filepath: str) -> str:
    """Return a short SHA-256 hex digest based on path + file size + mtime.

    This is intentionally lightweight — we do NOT hash the full file content
    (which can be hundreds of MB).  The combination of path, byte-size, and
    modification time is unique enough in practice for a local session cache.
    """
    try:
        st  = os.stat(filepath)
        return _fingerprint_of(filepath, st.st_size, st.st_mtime)
    except OSError:
        return hashlib.sha256(filepath.encode()).hexdigest()[:16]


def _fingerprint_of(filepath: str, size: int, mtime: float) -> str:
    """The fingerprint of a file of this size and time at this path."""
    return hashlib.sha256(f"{filepath}|{size}|{mtime}".encode()).hexdigest()[:16]


_SIGNATURE_BLOCK = 1 << 20          # bytes read at the start, middle and end


def _content_signature(filepath: str) -> str:
    """SHA-256[:32] of the file's size and of 1 MiB at its start, middle and
    end: says that two files are the same recording wherever they are and
    whatever their dates, without reading hundreds of MB. "" if unreadable."""
    try:
        size = os.stat(filepath).st_size
        h = hashlib.sha256(str(size).encode())
        with open(filepath, "rb") as fh:
            for start in (0, size // 2, max(0, size - _SIGNATURE_BLOCK)):
                fh.seek(start)
                h.update(fh.read(_SIGNATURE_BLOCK))
        return h.hexdigest()[:32]
    except OSError:
        return ""


def _recording_identity(filepath: str) -> dict:
    """What a session file says of its recording, to find it again once the
    recording is moved or renamed (find_moved_session)."""
    try:
        size = os.stat(filepath).st_size
    except OSError:
        size = -1
    return {"path": filepath, "size": size, "content": _content_signature(filepath)}


_HEAD_CHARS = 16_384


def _read_head(sp: Path) -> dict:
    """The payload of session file *sp* without its state (tens of MB),
    which save_session() writes last. {} when it cannot be read so."""
    try:
        with open(sp, "r", encoding="utf-8") as fh:
            text = fh.read(_HEAD_CHARS)
        head, found, _ = text.partition('\n  "state":')
        d = json.loads(head.rstrip().rstrip(",") + "}") if found else {}
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def find_moved_session(filepath: str) -> "Optional[tuple[Path, str]]":
    """(session file, path the recording had) of the latest session saved for
    this same recording under another path, or None.

    A session file is named after its recording's path, size and time, so
    moving or renaming the recording (or its folder) left it unfound. Only a
    proven match counts, never the name alone:

    - sessions that hold the recording's identity: same size and content;
    - older ones: the registry knows the path they were saved for, and that
      path with THIS file's size and time gives their fingerprint.
    """
    try:
        st = os.stat(filepath)
    except OSError:
        return None
    found: "list[tuple[str, Path, str]]" = []          # saved at, file, old path

    content: "Optional[str]" = None
    for sp in SESSION_DIR.glob("*" + SESSION_SUFFIX):
        head = _read_head(sp)
        rec = head.get("recording")
        if not isinstance(rec, dict) or rec.get("size") != st.st_size:
            continue
        if content is None:
            content = _content_signature(filepath)
        if content and rec.get("content") == content and rec.get("path") != filepath:
            found.append((str(head.get("saved_at") or ""), sp, str(rec.get("path") or "")))

    from ecg.io import db
    for row in db.saved_sessions():
        old = row["filepath"]
        if old == filepath or row["fingerprint"] != _fingerprint_of(old, st.st_size, st.st_mtime):
            continue
        sp = Path(row["session_path"])
        if sp.is_file():
            found.append((row["saved_at"], sp, old))

    if not found:
        return None
    _, sp, old = max(found, key=lambda f: f[0])
    return sp, old


def _session_path(filepath: str) -> Path:
    """Return the canonical .ecgsession path for *filepath*."""
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(filepath).stem + "_" + _file_fingerprint(filepath)
    return SESSION_DIR / (stem + SESSION_SUFFIX)


def _quarantine(sp: Path, reason: str) -> None:
    """Move a bad/stale session file aside instead of deleting it outright.

    A previous version of this module called ``sp.unlink()`` in every
    corrupt/mismatched/outdated case — including when a *partially written*
    file (e.g. the process was killed mid-save, before atomic writes were
    added to ``save_session``) failed to parse. That silently destroyed the
    user's last save with no way to recover it. Quarantining keeps at most
    one aside copy per canonical session path (a fresh quarantine replaces
    any previous one), so repeated failed load attempts on the same broken
    file don't accumulate junk in the session directory.
    """
    try:
        stale_path = sp.with_suffix(sp.suffix + ".stale")
        sp.replace(stale_path)
        log.info("load_session: quarantined %s → %s (%s)", sp, stale_path, reason)
    except OSError as exc:
        log.warning("load_session: could not quarantine %s: %s", sp, exc)


def save_session(filepath: str, state: dict) -> Path:
    """Serialise *state* to a JSON ``.ecgsession`` file in the cache dir.

    The payload embeds a version tag and a file fingerprint so load_session()
    can reject stale or mismatched caches.  All numpy arrays and DataFrames
    must be pre-converted to JSON-compatible form before calling this function
    (the caller uses ``_serialise_results`` for the ``results`` sub-key).

    Written atomically (temp file in the same directory, then an atomic
    rename) so a crash or kill mid-write can never leave a truncated
    ``.ecgsession`` file at the canonical path — the reader always sees
    either the previous complete save or the new one, never a torn write.

    Returns the path of the written file.
    """
    out_path = _session_path(filepath)
    payload  = {
        "version":     SESSION_VERSION,
        "fingerprint": _file_fingerprint(filepath),
        "saved_at":    datetime.now().isoformat(),
        "recording":   _recording_identity(filepath),
        "state":       state,               # last: _read_head stops before it
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, cls=_SessionEncoder, indent=2, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)   # atomic on the same filesystem
    log.info("Session saved → %s  (%d bytes)", out_path, out_path.stat().st_size)
    return out_path


def set_project_in_session_file(path: "str | Path", old: str, new: str) -> bool:
    """The saved Project (Recording sheet) of the session file *path* set to
    *new* when it is *old* (case and spaces ignored); written atomically,
    nothing else changed. True when changed."""
    sp = Path(path)
    try:
        with open(sp, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        fields = (payload.get("state") or {}).get("recording_fields")
        if not isinstance(fields, dict):
            return False
        cur = str(fields.get("project_name") or "")
        if cur.strip().casefold() != str(old or "").strip().casefold():
            return False
        fields["project_name"] = new
        tmp = sp.with_suffix(sp.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, sp)
        return True
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("session project not renamed (%s)", type(exc).__name__)
        return False


def load_session(filepath: str) -> "Optional[dict]":
    """Load a previously-saved session for *filepath*, or return None.

    A recording moved or renamed since gets the session saved under its old
    path (find_moved_session), that path in the state's "moved_from"; the
    next save writes one for the new path.

    Returns None (silently) if:
    • no cache file exists
    • the cache is for a different file (fingerprint mismatch)
    • the schema version is outdated
    • the file is corrupt / unreadable

    Legacy pickle sessions are quarantined without deserialisation because
    pickle can execute arbitrary code during loading.
    """
    sp = _session_path(filepath)
    if not sp.exists():
        moved = find_moved_session(filepath)
        return _load_moved(*moved) if moved is not None else None

    # ── Try JSON (v5+) ──────────────────────────────────────────────────
    try:
        with open(sp, "r", encoding="utf-8") as fh:
            payload = json.load(fh, object_hook=_session_decode_hook)
        version = payload.get("version")
        if version not in (SESSION_VERSION, 5):
            log.info("load_session: version mismatch (%s vs %d) — ignoring cache",
                     version, SESSION_VERSION)
            _quarantine(sp, f"version {version} vs {SESSION_VERSION}")
            return None
        if payload.get("fingerprint") != _file_fingerprint(filepath):
            log.info("load_session: fingerprint mismatch — file changed, ignoring cache")
            _quarantine(sp, "fingerprint mismatch")
            return None
        if version == 5:
            state = payload["state"]
            save_session(filepath, state)
            log.info("load_session: migrated v5 JSON → v%d", SESSION_VERSION)
            return state
        log.info("Session loaded ← %s  (saved %s)", sp, payload.get("saved_at", "?"))
        return payload["state"]
    except (json.JSONDecodeError, UnicodeDecodeError):
        _quarantine(sp, "legacy pickle loading disabled for security")
        log.warning("Ignoring non-JSON session %s; legacy pickle is not loaded", sp)
        return None
    except Exception as exc:
        log.warning("load_session: failed to read %s: %s", sp, exc)
        return None


def _load_moved(sp: Path, old_path: str) -> "Optional[dict]":
    """The state of session file *sp*, saved when the recording was at
    *old_path*. Only read: the file stays as it is, for the recording may
    still be there too (a copy)."""
    try:
        with open(sp, "r", encoding="utf-8") as fh:
            payload = json.load(fh, object_hook=_session_decode_hook)
        if payload.get("version") not in (SESSION_VERSION, 5):
            return None
        state = payload["state"]
        state["moved_from"] = old_path
    except Exception as exc:
        log.warning("load_session: failed to read %s: %s", sp, exc)
        return None
    log.info("Session loaded ← %s  (recording moved or renamed since)", sp)
    return state


def session_exists(filepath: str) -> bool:
    """Cheap existence check for callers that only need a yes/no (e.g. a UI
    status label), equivalent to ``load_session(filepath) is not None`` but
    without the full JSON-parse-and-deserialize cost.

    The file's fingerprint (size + mtime) is already baked into the
    canonical session filename by _session_path(), so a plain ``exists()``
    on that path already answers "is there a session cache for this exact
    file state" -- the extra work load_session() does beyond that (parsing
    the JSON body, checking the embedded version/fingerprint fields again)
    only matters to callers that are about to actually use the loaded
    state, not ones just deciding what a status label should say.
    """
    return _session_path(filepath).exists() or find_moved_session(filepath) is not None


def load_rr_series(filepath: str) -> "Optional[np.ndarray]":
    """Return the cached RR-interval series (ms, one value per beat) for
    *filepath*, or None if no session is cached or it has no results.

    Reads the same sidecar save_session()/load_session() use -- built for
    lightweight previews (e.g. a recent-files sparkline) that need a beat
    series without re-running detection or touching the raw recording.
    """
    state = load_session(filepath)
    if not state:
        return None
    results_raw = state.get("results")
    if not results_raw:
        return None
    from ecg.io.loaders import _deserialise_results
    results = _deserialise_results(results_raw)
    rr_df = results.get("rr_df")
    if rr_df is None or "RR_ms" not in getattr(rr_df, "columns", []):
        return None
    return rr_df["RR_ms"].to_numpy()


def delete_session(filepath: str) -> bool:
    """Delete any cached session for *filepath*.  Returns True if deleted.

    Those saved before the recording was moved go too, else they would come
    back at the next opening; not those of a copy still at its place."""
    deleted = False
    sp = _session_path(filepath)
    if sp.exists():
        sp.unlink()
        log.info("Session deleted: %s", sp)
        deleted = True
    while (moved := find_moved_session(filepath)) is not None and not os.path.exists(moved[1]):
        moved[0].unlink()
        log.info("Session deleted: %s", moved[0])
        deleted = True
    return deleted





# ════════════════════════════════════════════════════════════
#  THEME DIALOG
# ════════════════════════════════════════════════════════════
