# Changelog

What changed from one version of Tom ECG Analysis to the next, for the people
who use it. Versions are the tags of this repository; the ready-to-run apps of
each are on the [Releases page](https://github.com/AlphazZ9/Tom-ECG-Analysis-App/releases).
Built from the release notes and the pull requests (#n).

A change that can move a result is marked **Results**: re-analyse the
recordings concerned before comparing them with older exports.

## 6.4.0 — 2026-12-16

### Results
- **Wavelet (CWT) detection finds the beats it missed.** It lost 6–20 % of
  the beats of the synthetic benchmark recordings: a P wave (or a T wave, or
  a breathing burst) a few tens of ms from an R was sometimes kept in its
  place, and its final score cut always dropped the weakest ~10 % of the
  candidates, true beats included. Among peaks closer than a minimal RR only
  the strongest is now kept, and a candidate under the score cut is kept
  when it has the shape and energy of the average beat. Synthetic recordings
  (250–750 bpm, fs 1 000–10 000 Hz, breathing bursts): F1 0.92 → 0.99, level
  with Envelope Max. Auto stays the default. **Re-detect** recordings whose
  peaks were found with Wavelet.
- **Breathing (experimental): movement no longer erases the breaths.** A
  movement of a second or two that was not marked as noise made the
  breathing rhythm read ~0.2 Hz; the envelope, smoothed to that rhythm, lost
  most breaths (41 found of ~300 on the synthetic reference recording).
  Such stretches (activity far above its usual level for longer than a
  breath) are now left out automatically, like noise; the status line and
  the export say how many. Auto-tune also keeps only the bands that agree
  on the rhythm most bands find (a 50 Hz band could show the ECG's own slow
  drift as a "rhythm"). Synthetic benchmark (`tools/breath_bench.py`): F1
  with no movement marked 0.23 → 0.93; faint bursts with the beat
  subtracted 0.49 → 0.88. **Re-run the Breathing tab** on recordings whose
  breaths were found before.
- **No Max RR by default: a bradycardia stays in the heart rate and HRV.**
  Max RR used to default to 333 ms (180 bpm, an awake mouse): every longer
  RR interval was excluded from the heart rate (mean, min) and from HRV,
  so a severe bradycardia vanished from the results without being asked.
  The Max RR field is now empty by default, meaning no upper bound; type a
  value to exclude longer intervals as before. Min RR is unchanged (it also
  merges double detections). Re-analyse recordings with slow episodes
  before comparing them with older exports. Sessions saved with a Max RR
  keep it.
- When a Max RR is set and runs of consecutive intervals exceed it (a slow
  rhythm, not isolated missed beats), Analyze says how many and how slow,
  and offers a Max RR that keeps them.
- **Wavelet (CWT) detection: the beats of real recordings too.** On real
  1 kHz recordings it still missed 6 % of the beats (up to half on some):
  the R was placed on the steep rebound after the S wave (~7 ms late), whose
  small prominence then failed the threshold, and its score cut, rescued
  only by the shape of the average beat, still dropped true beats. The R is
  now the highest point near the QRS, and a candidate under the score cut is
  kept when it has the energy of a beat. 300 s of the 7 worst recordings:
  beats found 49–93 % → 99.4–100 %, no extra peak. **Re-detect** recordings
  whose peaks were found with Wavelet.

### Faster
- **Tabs and scrolling**: a tab opened after Analyze all renders each
  figure once, when the tab's layout has settled (it was rendered two or
  three times); the Breathing tab no longer redraws its figure each time it
  is opened; a wheel notch runs one handler instead of one per plot (about
  45); a page being scrolled with the wheel keeps scrolling when a plot
  comes under the pointer (the plot zooms once the wheel has rested 0.4 s);
  the twice-a-second status refresh no longer redraws the Report tab's
  Breathing box. Results unchanged.

### Tools
- **Detection benchmark** (`python -m tools.detection_benchmark`): scores
  every R-peak detector against the peaks you corrected by hand (the ML
  Detector's training examples), with the app's default settings:
  sensitivity, PPV, F1 and timing error, overall and by heart rate; the ML
  Detector by cross-validation (never on a recording it was trained on).
  `--search FOLDER` finds recordings moved since they were added. A test
  now checks each detector on synthetic recordings whose beats are known
  (300–700 bpm, with premature beats). Results unchanged.

### Added
- **ML Detector: heart rates of its training examples**: training keeps the
  lowest and highest mean heart rate of the recordings the model learnt
  from; the ML DETECTOR status, the training dialog and the training result
  show them, and an ML detection on a recording more than 10 % outside them
  ends with a warning in the status bar (check the peaks, or add a corrected
  recording at that rate and retrain). Models trained before take the range
  from their training examples still on disk. Results unchanged.

### Changed
- **Opening a file asks which channel to analyse.** No channel named "ECG"
  is looked for any more: the app lists the file's channels, the analysable
  ones to pick from (rate, duration, and "looks like an ECG" on the one that
  does, ticked first; the last channel chosen is ticked when the file has
  it), the others greyed out with the reason (empty input of a few ADC
  steps, flat, under 5 s). A file with a single analysable channel takes it
  without asking. A saved session reopens on its own channel.
  **Parameters → File & Subject → Open the most ECG-like channel directly**
  (off by default, remembered) skips the question: the channel that looks
  like an ECG opens at once, said on the status line (the list is still
  shown when no channel looks like one). **Choose…**
  beside Channel (it replaces List…) loads another channel of the open
  file. Results unchanged for a given channel.
- **The ⋯ menu is grouped.** Its entries sit under three headings,
  Analysis (Parameters, Reset to mouse ECG defaults), Appearance (Theme,
  Switch to dark / light mode) and Help (Keyboard shortcuts with F1 at the
  right, Open log folder), without the two odd icons. Clear session cache
  comes last, apart and in red, and now asks before deleting the open
  recording's saved session. Results unchanged.

### For developers
- **No more changelog conflicts between pull requests**: each pull request
  adds its own file in `changelog.d/` instead of editing `CHANGELOG.md`;
  `python -m tools.changelog --collect --version X.Y.Z` gathers them before
  a release (see `changelog.d/README.md`). `CHANGELOG.md` also merges with
  `merge=union` in git.

## 6.3.0 — 2026-12-10

### Results
- **R-peak detection below ~450 bpm** (#48): the threshold's reference is the
  typical beat's prominence, not the median of every candidate. Recordings
  at 250–400 bpm no longer get a peak on the noise between beats (a real
  300 bpm recording: 14 % → 0.1 % of RR intervals under half the local
  median). Above ~450 bpm the peaks are unchanged.
- **Signal quality score** (#46): independent of the heart rate —
  100 × beat correlation × beats not missed × (1 − 2 × extra beats); good ≥ 80,
  fair ≥ 50; the analysable time is shown beside it. Indicator only: no other
  result depends on it.
- **Missing samples** (#43): stretches of NaN / infinite samples become
  automatic noisy regions (left out of RR, HRV and breathing); before, such a
  file gave no peak at all.

### Added
- **Chart colour palettes**: **⋯ → Theme…** offers 20 palettes for the
  charts only (Classic by default, colour-blind safe Okabe-Ito and Paul Tol
  palettes, Viridis, Plasma, Graphite…), with either Light or Dark. Exported
  figures use the palette on white. Colours with a meaning (threshold,
  rejected peaks, artefacts, noise, arrhythmia types, waves) do not change.
  Results unchanged.
- **Analyze all** (#47) computes every module in one click (core, epochs,
  autonomic, intervals, events, breathing; Intervals and Breathing optional in
  Parameters); a second click stops it.
- **Breathing in the exports, experimental** (P3-2): Excel sheet
  *Breathing (experimental)*, `breathing.*` rows of the Metrics sheet and
  Prism, a block in the text report, a ZIP figure, and an Include tick on the
  Report tab.
- **Log file** (#44): `ecg.log` in the log folder (**⋯ → Open log folder**),
  every unexpected error written with its traceback.
- **`--self-test`** (P1-5): the app checks it can start and compute
  (libraries, a detection, worker processes, the main window); run on every
  app the build makes.
- **macOS launcher**: after installing, checks that Python's Tk is 8.6;
  on Tk 9 (20–40× slower drawing on macOS) it reinstalls Python once, then
  stops with a message. Not yet tried on a real Mac.
- [Troubleshooting](docs/TROUBLESHOOTING.md) (English) /
  [Dépannage](docs/DEPANNAGE.md) (French), and how to uninstall in the
  READMEs.

- **One compute rule** (P2-3): Time course views that take under a second
  (Epochs, Sliding without LF / HF, Autonomic) are computed when shown, with
  *Compute automatically* (on by default, replaces *Auto-run after
  analysis*); every Compute button shows the state of what it computes
  (● ◆ ○ ◐). Results unchanged.

### Fixed
- Empty figures say the first step still to do (open a recording, find the R
  peaks), then the button that fills them; messages that named a former
  **Analyze** button now say **Analyze all**.
- Header file chip: interface font, a long name cut in its middle
  (`bench…mat`) with the full name and folder on hover, and kept readable
  at 1280 px (the progress area gives way first). The *Detectors agree*
  note wraps instead of being cut.
- No silent error handler left that hid a result or a bug (#45): failures are
  shown or logged.

### For developers
- [Dependencies](docs/DEPENDENCIES.md): every library, its use, tested version
  and licence. PyWavelets, imported by the wavelet detector but installed only
  through neurokit2, is now listed and pinned (1.10.0, the version already
  installed): the one-click launchers reinstall the libraries once.
- Golden master of the real app, tab smoke test, performance baseline (#42).
- Tests on macOS (Apple Silicon) in the CI, a time limit per test, ruff
  (error rules) in the CI.
- `theme.py` sets its colours and fonts by plain assignments.
- The PySide6 prototype is archived in `docs/archive/qt_view/`.
- `tools/screenshots.py` retakes the user guide's pictures from the real app.

## 6.2.5 — 2026-12-07

- One density across the tabs, a status bar at the bottom, help behind **?**
  (#36).
- Breathing: breaths edited by hand, flagged events kept or excluded, local
  breath spacing (#37); review and Compare view (#38); trace window,
  Breath / Noise annotation, average-beat subtraction, detection scoring
  (#41).
- macOS: lags and lost clicks fixed (#38); edit previews under the mouse,
  tachogram Y range, faster start-up (neurokit2 loaded on first use) (#40).
- The tab bar fits nine tabs; review findings of #24–#38 fixed (#39).

## 6.2.4 — 2026-12-03

- Breathing: slow breathing no longer split by extra peaks (#33); one view at a
  time, pauses and sighs checked by the user (#34).

## 6.2.3 — 2026-12-02

- Frequency HRV around noisy regions; keyboard keys chosen by the user (#30).
- Compare segments end to end, Δ HR first, missed beats in Review, channel
  choice, polarity hint, zoom and edit-button fixes (#31).
- Breathing tab; breathing rows and HR tachograms in Compare segments (#32).

## 6.2.2 — 2026-11-27

- The key "0" is left out of suggested annotations and stim markers (#27).
- No sensitive value written in clear in the logs (#20).
- Repository tidied (release check, archived notes, READMEs) (#28).

## 6.2.1 — 2026-11-25

- The app version in the header and the window title (#25).

## 6.2.0 — 2026-11-24

- Group tab: exact time course, metric families; group Poincaré back in
  Compare segments (#23); Poincaré figure exported in 2 columns (#22).
- Group sources, noisy regions, annotation suggestions; faster start-up (#24).

## 6.1.0 — 2026-11-21

- Prism export: one table per metric and template filling; subject and sex
  from the file name (#17).
- Group tab (compare animals by group / sex) and a steadier display (#18).

## 6.0.2 — 2026-11-19

- Compare segments: reference choice, pairwise and pairs modes, per-pair
  tachograms; fixed-size Poincaré (#15).
- Spike2 `.smr` files, a clearer ML detector, Compare segments in sessions,
  stim-relative configurations, all-pairs group analysis (#16).

## 6.0.1 — 2026-11-16

- Shorter READMEs, details in `docs/` (#13); the app icon (#14).

## 6.0.0 — 2026-11-16

First version with ready-to-run apps (Windows, macOS) and the one-click
launcher (#11, #12).
- ML R-peak detector trained from your corrections (#2).
- Abnormal Events, new analysis features and the User Guide (#5); toolbar
  redesign, simpler Intervals tab (#6); cohort trend chart (#7).
- Redesign, Compare segments, rolling-median PR / QT, CSI / CPI (#8).
- The 20 high / medium bugs of the November audit fixed (#9); tab heads
  reliable on macOS (#10).
