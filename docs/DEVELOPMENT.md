# Development

*[Back to the README](../README.md) · [Methods](METHODS.md) · [Building and publishing the apps (FR)](../packaging/README_BUILD.md)*

Running from source, the code layout, and how the one-click launchers and the
standalone apps are made.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Project layout](#project-layout)
- [Notes for contributors](#notes-for-contributors)
- [One-click launchers: full details and internals](#one-click-launchers-full-details-and-internals)
- [Standalone apps and publishing a version](#standalone-apps-and-publishing-a-version)

## Requirements

- Python ≥ 3.10
- See [`requirements.txt`](../requirements.txt) for the full dependency list, and
  [Dependencies](DEPENDENCIES.md) for what each one is for, its tested version
  and its licence.
  `h5py` is required only for MATLAB v7.3/HDF5 files; `pzfx` only for
  GraphPad Prism export.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate    # macOS / Linux

pip install -r requirements.txt
# — or, for an editable install that also registers the `ecg-analysis`
#   console script and makes `import ecg` work from anywhere —
pip install -e .
```

## Usage

```bash
python -m ecg          # preferred entry point
python ecg_app.py       # backward-compatible entry point (same app)
ecg-analysis            # after `pip install -e .`
```

## Project layout

```text
.
├── ecg/
│   ├── __init__.py       # package version, architecture overview
│   ├── __main__.py       # `python -m ecg` entry point
│   ├── core/             # pure NumPy/SciPy/pandas — no UI, no file I/O
│   │   ├── models.py         # species physiology constants, experimental-context
│   │   │                     # reference ranges (built-in + user-editable custom),
│   │   │                     # shared dataclasses
│   │   ├── filtering.py      # bandpass, notch, normalize, downsample
│   │   ├── detection.py      # R-peak detection, RR artifacts, rhythm /
│   │   │                     # abnormal-event classification (incl. AV delay)
│   │   ├── analysis.py       # HRV time/freq/non-linear (incl. multiscale
│   │   │                     # entropy), interval stats
│   │   ├── autonomic.py      # time-resolved CSI / CPI (Candia-Rivera 2025)
│   │   ├── spwvd.py          # time-resolved LF / HF (smoothed pseudo WVD)
│   │   ├── event_locked.py   # pre / post window means, Wilcoxon, ks / kp
│   │   │                     # calibration, per-subject aggregation
│   │   ├── wave_template.py  # beat-template calibration & delineation
│   │   ├── annotation_suggest.py # annotations suggested from marker /
│   │   │                     # keyboard channels and stimulus pulses
│   │   └── ml_detector.py    # classical-ML R-peak detector, trainable from
│   │                         # reviewed recordings, hold-out confusion matrix
│   ├── io/                # file formats and persistence
│   │   ├── loaders.py        # Spike2 .smr, .mat / HDF5 signal and marker loading
│   │   ├── event_channels.py # marker, keyboard and stimulus channels of a file
│   │   ├── group_data.py     # the group table (one animal per recording)
│   │   ├── group_compare.py  # Group tab analyses and statistics
│   │   ├── session.py        # session save/load (JSON)
│   │   ├── export.py         # Excel and GraphPad Prism exporters
│   │   └── db.py             # SQLite recording registry + event-locked
│   │                         # cohort table
│   └── ui/                # CustomTkinter desktop application
│       ├── app.py             # ECGApp main window (full-width layout, no sidebars)
│       ├── app_*.py, tab_*.py # ECGApp mixins: header, detection bar and one module per tab
│       ├── context_strip.py, tabbar.py, freshness.py # strip, tab states
│       ├── report_view.py     # Report tab and text report helpers (pure, tested)
│       ├── *_controller.py    # one controller per responsibility (SRP):
│       │                      # analysis, detection, signal, navigation,
│       │                      # session, export, event-locked
│       ├── autonomic_view.py  # Time course > Autonomic helpers (pure, tested)
│       ├── event_locked_view.py # Event-locked panel + ks / kp calibration
│       │                      # helpers (pure, tested)
│       ├── theme.py           # colour/font presets, live theme propagation
│       ├── plots.py           # matplotlib ↔ Tk canvas bridge
│       ├── dialogs.py         # secondary windows (theme, artifact review,
│       │                      # ML training, ks / kp calibration...)
│       ├── popover.py         # floating panels: Recording sheet, Filters, ⋯, Report > More
│       ├── widgets.py         # reusable widget factories (stat tiles, quality gauge)
│       ├── wave_editor.py     # wave-template mini editor
│       └── state.py           # UI-facing state dataclasses
├── ecg_app.py             # thin backward-compatible entry point
├── setup.py               # `pip install -e .` packaging
├── requirements.txt
├── docs/                # User Guide, Methods, Glossary, this file
│   └── archive/          # dated working notes (audits, hand-over) and the
│                         # archived PySide6 prototype (qt_view/), for the record
├── packaging/           # PyInstaller spec, constraints.txt, README_BUILD.md
├── tests/               # pytest suite (core, io, ui, golden), run by .github/workflows/tests.yml
├── tools/               # build_icons.py (app icons), golden_snapshot.py, perf_baseline.py,
│                        # breath_bench.py, screenshots.py (the guide's pictures),
│                        # detection_benchmark.py (detectors vs hand-corrected peaks)
├── Lancer ECG.bat / Lancer ECG.command  # one-click launchers
└── README.md / README.fr.md
```

`ecg.core` has no dependency on `ecg.ui` or `ecg.io` — the detection and HRV
algorithms are pure functions that can be tested, scripted, or reused without
launching the GUI.

## Notes for contributors

- Run `python -m pytest -q` for the automated suite. It covers detection,
  HRV interval validation, segment statistics, and ML persistence/splitting;
  GUI workflows, file-format variations, and wave delineation still need
  broader integration coverage.
- **Logging** (`ecg/logging_setup.py`): `python -m ecg` writes the "ecg"
  logger (INFO and up) and every other one (WARNING and up, Python warnings
  included) to a rotating `ecg.log` (⋯ → Open log folder). Uncaught
  exceptions in the main thread, in worker threads and in Tk callbacks are
  logged with their traceback; Tk callback errors also open the error
  dialog (once a minute at most). Use `log = logging.getLogger("ecg")` and
  log what you would otherwise swallow.
- **Golden master** (`tests/golden/`): the real app runs headless, in its own
  process, on three synthetic recordings rebuilt from a fixed seed
  (`tests/golden/recordings.py`: 600 bpm with breathing and artefacts, 450 bpm
  with premature beats and a dropped beat, 700 bpm noisy with baseline wander).
  It loads and clicks **Analyze all**, whose chain (`ecg/ui/pipeline.py`)
  computes core, epochs, autonomic, intervals, events (after intervals: the
  classification uses the PR intervals) and breathing; every step must end up
  to date. Then it opens every tab. Every metric of the Excel export, the R peaks, the epoch
  table and the breathing result must match `tests/golden/<name>.json`
  (relative tolerance 1e-6), and no step or tab may raise. A change of results
  fails the test; when it is intended, run
  `python tools/golden_snapshot.py --update` and commit the JSON diff with the
  change, so the reviewer sees exactly which numbers moved. The runs use an
  empty HOME, so your own detector model and preferences are not read. Make
  the references in an environment installed with
  `pip install -r requirements.txt -c packaging/constraints.txt` (the shipped
  versions, recorded in each JSON); with other versions (the CI's "newest
  deps" job) a difference is listed in full as an expected failure (xfail).
- **Reliability reference** (`python -m tools.reliability_benchmark`): the five
  detectors and the HRV on synthetic traces whose beats are known (sampling
  rates, noise, drift, large J wave, missing beats), at ±5 and ±10 ms.
  `tests/reliability` compares them with `reference.json`; `--compare` prints
  before / after, `--update` rewrites the reference, `--annotated FOLDER`
  scores real recordings beside a `<name>.beats.csv` (column `time_s`). Known
  defects are strict expected failures in `test_known_defects.py`: remove the
  marker with the correction, and add the table to
  `docs/audit/JOURNAL_FIABILITE.md`.
- **Detection benchmark** (`python -m tools.detection_benchmark --out bench`):
  every detector, with the default settings, against the R-peaks corrected
  by hand that the ML Detector's training examples keep (`~/.ecg_sessions/
  ml_training`): sensitivity, PPV, F1 and timing error (±5 ms tolerance, F1 at ±10 ms beside,
  `ecg/core/peak_scoring.py`), overall, by heart-rate band and per recording
  (`bench/benchmark.csv`). The channel, crop and noisy regions come from each
  recording's saved session; the ML Detector is cross-validated (5 groups of
  recordings). `--search FOLDER` finds moved recordings by name. Run it
  before and after a change to detection. `tests/core/test_detection_benchmark.py`
  does the same in CI on synthetic recordings whose beats are known, with a
  floor per detector.
- **Changelog**: a pull request adds its own file in `changelog.d/`
  (`### Section` headings, then the entries as they will read) and never
  edits `CHANGELOG.md`, so pull requests open together don't conflict.
  `python -m tools.changelog` previews the result; before a release,
  `--collect --version X.Y.Z` writes it into `CHANGELOG.md` and deletes the
  fragments. See `changelog.d/README.md`.
- `python tools/perf_baseline.py --minutes 30` times each step on a synthetic
  recording; paste its table before and after a change touching the pipeline.
- `python tools/screenshots.py RECORDING` retakes the user guide's pictures
  in `docs/screenshots` from the real app (`--only 04,05` for some of them,
  `--list` for the names); without a recording it uses a synthetic one.
- The UI is a single large window (`ecg/ui/app.py`) delegating to per-concern
  controllers in `ecg/ui/*_controller.py` — see each controller's docstring
  for its area of responsibility.
- Interpret measurements using reference data appropriate to the animal
  strain and experimental protocol; the application does not currently grade
  metrics against protocol-specific reference ranges.

## One-click launchers: full details and internals

For users who just want to run the app (no Python knowledge needed). Get
the repository folder (`git clone`, or on GitHub **Code > Download ZIP**,
then extract the whole ZIP), and double-click the launcher in that folder:

| System | Launcher |
| --- | --- |
| Windows | `Lancer ECG.bat` |
| macOS (Apple Silicon or Intel) | `Lancer ECG.command` |

- **First launch: an Internet connection is required.** The launcher
  installs [uv](https://docs.astral.sh/uv/) if it is missing, a private
  Python 3.12 (never your system Python, nor Apple's Python with its old
  Tk 8.5) and the libraries from `requirements.txt` — a few minutes and
  roughly 400 MB. A window shows the progress (messages in French).
- **Later launches** start the app directly, in a few seconds, and work
  offline. Libraries are reinstalled automatically only when
  `requirements.txt` changes (e.g. after updating the folder).
- **Folder used** (delete it to reinstall from scratch; your settings in
  `~/.ecg_*` are not touched):
  - Windows: `%LOCALAPPDATA%\TomECG` (uv's download cache is in
    `%LOCALAPPDATA%\uv\cache`).
  - macOS: `~/Library/Application Support/TomECG` (cache: `~/.cache/uv`).
- **Windows:** the app opens without a console window; Python errors, if
  any, are written to `dernier_lancement.log` in the folder above. Running
  `"Lancer ECG.bat" debug` from a command prompt keeps the console open to
  show errors. If SmartScreen warns about the file, click *More info >
  Run anyway*.
- **macOS, first launch (Gatekeeper):** on macOS 15 (Sequoia) or later,
  double-click once, click **Done**, then open *System Settings > Privacy &
  Security*, scroll down, click **Open Anyway** next to `Lancer ECG.command`
  and confirm with your password. On macOS 14 or earlier, right-click (or
  Ctrl-click) `Lancer ECG.command` > **Open**, then confirm. Only needed
  once. If that is not enough, run in Terminal: `xattr -d com.apple.quarantine "/path/to/Lancer
  ECG.command"` (drag the file into the Terminal window to type its path),
  and `chmod +x` on the same path if macOS says the file is not executable.
  The macOS launcher was tested from the Terminal on an Apple Silicon Mac
  (macOS 26).

**Internals.** The launchers install the libraries of `requirements.txt`
pinned to the tested versions of
[`packaging/constraints.txt`](../packaging/constraints.txt)
(`uv pip install --compile-bytecode -r requirements.txt -c packaging/constraints.txt`),
not the latest releases. `--compile-bytecode` matters: unlike pip, uv does not
write `.pyc` files at install time, so without it every start recompiles all
the libraries, and keeps doing so whenever `PYTHONDONTWRITEBYTECODE` is set
(on a MacBook Air, `import ecg.ui.app` took 6.6 s instead of 2.3 s). An
existing environment can be fixed in place with
`python -m compileall -q -j0 <venv>/lib/python3.12/site-packages`.

The launchers store a SHA-256 fingerprint of both files in the folder above
and reinstall only when one of them changes. They stop with an error
if `ecg_app.py`, `requirements.txt` or `packaging/constraints.txt` cannot be
found next to them, i.e. if the launcher was moved out of the extracted
repository folder.

The macOS launcher's last step (4/4) imports the app, then reads the
environment's Tk version. On Tk 9 or later (a different uv build of
3.12.11, or a `UV_PYTHON_INSTALL_DIR` shared with another Python) it
reinstalls Python (`uv python install --reinstall`) and the environment
once; if Tk is still 9 or later it stops with a message and writes no
fingerprint, so the next launch tries again. Only fresh installs and
updates are checked, not every start. This path was checked with stub `uv`
and `python` scripts on Linux, not on a Mac.

## Standalone apps and publishing a version

The ready-to-run apps (Windows, macOS Apple Silicon, macOS Intel) are built by
GitHub Actions from `packaging/ecg.spec` (PyInstaller) and published on the
[Releases page](https://github.com/AlphazZ9/Tom-ECG-Analysis-App/releases/latest).
How to publish a new version, and the first-launch warnings of these unsigned
apps, are explained in [`packaging/README_BUILD.md`](../packaging/README_BUILD.md)
(in French).

`--self-test` (`ecg/selftest.py`) starts the app without the user: libraries,
a detection on a synthetic ECG, `spawn` worker processes (each re-runs the
frozen executable) and the main window, then exits 0 or 1 with a report
(`--report PATH`, else `self_test.txt` in the log folder). `build-apps.yml`
runs it on all three builds, also on pull requests that touch the packaging,
the entry point or the dependencies. `tests.yml` runs the suite on Windows,
macOS (Apple Silicon) and Linux, with `pytest-timeout` (`PYTEST_TIMEOUT=600`
s per test) so a hanging test fails instead of freezing the job.
