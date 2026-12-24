# Troubleshooting

*[Version française](DEPANNAGE.md)*

Start with the log and the self-test: together they say what went wrong in
most cases, and they are what to send with a bug report.

## Where is the log?

**⋯ → Open log folder** in the app opens it. Otherwise:

| System  | Folder                                                    |
|---------|-----------------------------------------------------------|
| macOS   | `~/Library/Logs/TomECG`                                    |
| Windows | `%LOCALAPPDATA%\TomECG\Logs`                               |
| Linux   | `~/.local/state/tomecg/logs` (or `$XDG_STATE_HOME/tomecg/logs`) |

Send `ecg.log` (and `ecg.log.1`… if the problem is older). Each start writes
the app, Python, Tk and library versions; every unexpected error is written
with its full traceback, even when no dialog was shown. Five files of 1 MB
at most are kept. The log holds file paths and messages, no signal data.

The one-click launcher has its own log for errors before the app starts:
`dernier_lancement.log` in `%LOCALAPPDATA%\TomECG` (Windows).

## The app does not start: run the self-test

The self-test checks the libraries, a peak detection on a synthetic ECG, the
worker processes and the main window (opened, then closed), and writes OK or
FAIL with the error for each step. It changes nothing.

- Standalone app, Windows (PowerShell, in the extracted folder):
  `& ".\Tom ECG Analysis.exe" --self-test --report "$env:USERPROFILE\Desktop\self_test.txt"`
- Standalone app, macOS (Terminal):
  `"/Applications/Tom ECG Analysis.app/Contents/MacOS/Tom ECG Analysis" --self-test`
- From the code or the launcher's environment: `python -m ecg --self-test`

Without `--report` the report goes to the log folder (`self_test.txt`). If
the test passes but the app does not open on double-click, the computer
(antivirus, rights) is blocking it, not the app.

**Windows, "Failed to load Python DLL … python312.dll".** The extracted
folder is incomplete (extract the whole zip, not only the `.exe`), an
antivirus removed a file, or the folder sits in a synced OneDrive folder.
Details in [packaging/README_BUILD.md](../packaging/README_BUILD.md#dépannage)
(in French).

## macOS: "cannot be opened" (Gatekeeper)

Neither the app nor the launcher is signed by an Apple developer, so macOS
blocks the first opening.

- macOS 15 (Sequoia) or later: try to open it once, click **Done**, then
  *System Settings > Privacy & Security* > **Open Anyway**, and confirm with
  your password.
- macOS 14 or earlier: right-click (or Ctrl-click) > **Open** > **Open**.
- "is damaged and can't be opened" (common on Apple Silicon for a downloaded
  app): in Terminal, `xattr -cr "/Applications/Tom ECG Analysis.app"`.
  For the launcher: `xattr -d com.apple.quarantine "/path/to/Lancer ECG.command"`
  (drag the file into Terminal to type its path), and `chmod +x` on the same
  path if macOS says the file is not executable.

## Tcl/Tk: the window does not open, or the app is very slow on macOS

The interface uses Tk, shipped with Python.

- **"Can't find a usable init.tcl"** — Python from uv up to 3.12.11 looks
  for Tcl next to the virtual environment's Python. The app points Tcl and
  Tk at the base install itself; if you see this error, check that
  `TCL_LIBRARY` / `TK_LIBRARY` are not set to a wrong folder in your shell.
- **Very slow drawing on macOS** — Tk 9 draws 20 to 40 times slower than
  Tk 8.6 on macOS. The launcher installs Python 3.12.11 (Tk 8.6) for that
  reason, and the log warns "Tk 9 …" at start when the app runs on Tk 9.
  Running from your own Python: use a Python with Tk 8.6. Apple's own
  Python (`/usr/bin/python3`, Tk 8.5) is not supported.
- **Linux, "No module named tkinter"** — install your distribution's Tk
  package (e.g. `sudo apt install python3-tk`).

## Gaps in the signal (missing samples)

A file may hold missing samples (NaN or infinite values: a logger pause, a
lost packet, an export with gaps). They are found at load; each gap becomes
a noisy region of its own, note *Missing samples*, 50 ms wider than the gap
on each side, and the status line says how many gaps and how much time, in
orange. No R peak is taken from the gap or its margins, every RR interval
across it is left out of heart rate and HRV, and the Breathing tab looks
for no breath there. Before 6.3.0 such a file gave no peak at all: update
the app. More in the [user guide](USER_GUIDE.md) (*Missing samples*).

## No peaks, or far too many

- Check the sampling rate shown with the channel name in the header (it is
  asked when the file does not give it, and can then be corrected in the Recording sheet): a wrong rate shifts every window the detection uses.
- Slow hearts (below ~450 bpm: deep anaesthesia, bradycardia) are detected
  reliably since the fix listed in the [changelog](../CHANGELOG.md) (#48).
- Long flat or saturated stretches: mark them as noise (**Mark Noise**),
  then **Detect Peaks** again.

## Reset settings

Settings live in your home folder, one file each, and can be deleted while
the app is closed: `~/.ecg_theme.json` (appearance), `~/.ecg_marker_prefs.json`,
`~/.ecg_analyze_all.json`, `~/.ecg_segment_templates.json`,
`~/.ecg_wave_template.json`, `~/.ecg_ml_detector.json` / `.skops` (trained
detector) and the `~/.ecg_sessions` folder (saved sessions — keep it if you
want your sessions back). See [Uninstall](../README.md#uninstall).
