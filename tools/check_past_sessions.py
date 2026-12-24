"""Which saved sessions may rest on a wrong sampling rate or on Filtering ON,
or were detected with SG + Derivative (C5: lost or misplaced beats).

    python -m tools.check_past_sessions
    python -m tools.check_past_sessions --search "D:\\01_Expériences" --csv sessions.csv

Reads the saved sessions (~/.ecg_sessions) and the registry; it changes
nothing and opens the recordings read-only. For each session:

* Filtering: ON or OFF as the peaks were detected (kept in the session).
* Sampling rate: the session keeps the rate used, not where it came from. The
  .mat file is therefore opened again: "absente du fichier" means that the
  rate came from the Sampling rate entry, which can hold the one of the file
  opened before; "différente" that the file says another rate. A .smr file
  always holds its rate.

A session listed here is one to look at, not one that is wrong.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COLUMNS = ("session", "enregistre_le", "methode", "filtering", "fs_session", "fs_fichier",
           "fc_moyenne_bpm", "a_verifier", "raison", "fichier")


def registry_paths(db: Path) -> "dict[str, str]":
    """{session file name: recording path}, from the registry (read-only)."""
    if not db.exists():
        return {}
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT session_path, filepath FROM recordings").fetchall()
    except sqlite3.Error as exc:
        print(f"Registre illisible : {exc}", file=sys.stderr)
        return {}
    finally:
        con.close()
    # The path was written on the computer of the app: \ or /.
    return {str(s).replace("\\", "/").rsplit("/", 1)[-1]: str(f) for s, f in rows if s}


def check_session(path: Path, recording: str, index: "dict[str, list[str]]") -> "dict[str, Any]":
    from ecg.io.loaders import load_mat_signal
    from tools.detection_benchmark import find_moved
    state = json.loads(path.read_text(encoding="utf-8")).get("state") or {}
    prep = state.get("prepare_params") or state.get("filter_params") or {}
    filtered = not bool(state.get("no_filter_mode", prep.get("no_filter", True)))
    hr = ((state.get("results") or {}).get("hr") or {}).get("mean")
    fs = state.get("fs")
    reasons, fs_file = [], ""
    if filtered:
        reasons.append("Filtering ON")
    if prep.get("detection_method") == "sg_derivative":
        reasons.append("SG + Derivative : à refaire si détecté avant la correction C5")
    source: "Optional[str]" = recording if recording and Path(recording).exists() else (
        find_moved(recording, index) if recording and index else None)
    if recording.lower().endswith(".smr"):
        fs_file = "dans le fichier"
    elif source is None:
        reasons.append("fichier introuvable : fs non vérifiée")
    else:
        try:
            found = load_mat_signal(source, str(prep.get("channel") or ""))[3]
        except Exception as exc:
            reasons.append(f"fichier illisible : {exc}")
        else:
            if found is None:
                fs_file = "absente"
                if state.get("fs_source") != "entered":     # else confirmed by the user
                    reasons.append("fs absente du fichier : elle vient du champ de saisie")
            else:
                fs_file = f"{found:g}"
                if fs is None or abs(float(found) - float(fs)) > 1:
                    reasons.append("fs différente de celle du fichier")
    return {"session": path.name, "enregistre_le": state.get("saved_at", ""),
            "methode": prep.get("detection_method", ""), "filtering": "ON" if filtered else "OFF",
            "fs_session": fs, "fs_fichier": fs_file,
            "fc_moyenne_bpm": round(float(hr)) if isinstance(hr, (int, float)) else "",
            "a_verifier": "oui" if reasons else "non", "raison": " ; ".join(reasons),
            "fichier": source or recording}


def check_all(folder: Path, search: "list[str]") -> "list[dict[str, Any]]":
    from tools.detection_benchmark import index_recordings
    index = index_recordings(search) if search else {}
    paths = registry_paths(folder / "ecg_registry.db")
    out = []
    for p in sorted(folder.glob("*.ecgsession")):
        try:
            out.append(check_session(p, paths.get(p.name, ""), index))
        except (OSError, ValueError) as exc:
            out.append(dict.fromkeys(COLUMNS, "") | {"session": p.name, "a_verifier": "oui",
                                                     "raison": f"session illisible : {exc}"})
    return out


def main(argv: "Optional[list[str]]" = None) -> int:
    from ecg.core.models import SESSION_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sessions", type=Path, default=SESSION_DIR, metavar="FOLDER")
    ap.add_argument("--search", action="append", default=[], metavar="FOLDER",
                    help="where to look for recordings that have moved")
    ap.add_argument("--csv", type=Path, default=None, help="also write the full list here")
    args = ap.parse_args(argv)
    rows = check_all(args.sessions, args.search)
    flagged = [r for r in rows if r["a_verifier"] == "oui"]
    print(f"{len(rows)} sessions, {len(flagged)} à vérifier.")
    for r in flagged:
        print(f"- {r['session']} : {r['raison']} (fs {r['fs_session']} Hz, "
              f"FC {r['fc_moyenne_bpm'] or '?'} bpm, méthode {r['methode'] or '?'})")
    if args.csv:
        with open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, COLUMNS, delimiter=";")
            w.writeheader()
            w.writerows(rows)
        print(f"Liste complète : {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
