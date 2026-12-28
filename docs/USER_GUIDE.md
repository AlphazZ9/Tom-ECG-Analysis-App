# User Guide — ECG Analysis (Mouse Cardiac Toolkit)

*This is a walkthrough of the desktop application itself — what each tab
does and how to move through a typical analysis. For the full feature
list, installation, and project architecture, see the main
[README](../README.md).*

The screenshots in this guide were captured on a real recording,
*248 - Baseline 5 min* (300 s, ~350 bpm, 1749 beats), with one synthetic
"Stimulus" annotation at 150 s added to show the event-locked views; the
Parameters dialog screenshots come from a synthetic demo recording. Your own
recordings will look different; the workflow is identical.

## Contents

1. [Launching the app](#launching-the-app)
2. [Loading a recording](#loading-a-recording)
3. [R-peak detection](#r-peak-detection)
4. [Reading the Detection view](#reading-the-detection-view)
5. [HRV analysis](#hrv-analysis)
6. [Autonomic indices (CSI / CPI) — Candia-Rivera et al. 2025](#autonomic-indices-csi--cpi--candia-rivera-et-al-2025)
7. [Interval delineation](#interval-delineation)
8. [Abnormal events](#abnormal-events)
9. [Report tab](#report-tab)
10. [Parameters & interpretation](#parameters--interpretation)
11. [Exporting & saving your work](#exporting--saving-your-work)
    — [Experiments: which recordings make up which experiment](#experiments-which-recordings-make-up-which-experiment)
12. [Tips & troubleshooting](#tips--troubleshooting)

---

## Launching the app

```bash
python -m ecg          # preferred entry point
python ecg_app.py       # backward-compatible entry point
ecg-analysis            # after `pip install -e .`
```

The app has six analysis tabs and a report, organised by question:

| Tab | The question | Holds |
|-----|--------------|-------|
| **Signal & Detection** | Is the signal good and are the peaks right? | Signal, peak editing, quality panel |
| **Rhythm & HRV** | What are the rhythm and its variability over the window? | RR / HR, time domain, frequency, non-linear, RR asymmetry |
| **Time course** | How do they change over time? | Epochs, Sliding, Autonomic with Event-locked below (one selector) |
| **Compare segments** | Is window B different from window A? | Two windows: metric table, RR tachograms or Poincaré, export, group table |
| **Morphology & Intervals** | What does a beat look like and how long are its intervals? | Measure intervals, check them on the mean beat |
| **Events** | What happened that should not have? | Event ribbon, event list, ECG zoom |
| **Breathing** | How did the animal breathe? | Breaths found between the beats, rate, doubts pointed out, breaths and noise annotated by you |
| **Report** | What goes out? | Provenance, module states, Include, exports |
| **Group** | Do the animals of the experiment differ, by group or sex? | Group table, animals, figure, statistics, Prism |

Every tab but **Group** works on the recording open. **Group** works across
recordings and needs none open: it comes last in the tab bar, behind a rule,
on a tinted head, and its page opens with an *Across recordings* note.

Each tab head carries one state: ● up to date, ◆ out of date, ○ not
computed; hover it for the reason. The analyses cover the whole signal (or the
crop set in the Recording sheet); what they rest on (window, peaks, RR bounds,
exclusions, artifact correction) is listed in **Report → Provenance**.

The window opens on the **Signal & Detection** tab with no file loaded. The
header along the top (the file chip, **Open** with its **▾** recent files,
**Save Session**, **Detect Peaks**, **Analyze all**, **Export…**, undo / redo
and the **⋯** menu with Parameters, Theme, light / dark mode, keyboard
shortcuts (F1), reset to mouse defaults and clear session cache) stays visible
no matter which tab you're on — everything downstream of loading a file
starts from there.

**⋯ → Theme…** chooses Light or Dark for the whole window and, apart from
it, the **chart colours**: 20 palettes (Classic, the app's original colours,
by default; Okabe-Ito and three Paul Tol palettes safe for colour-blind
readers; Viridis, Plasma, Graphite for black-and-white printing…), each
shown with its trace, R-peak and filtered colours and its six series. A
palette colours the traces, the metrics and the segments and groups of
every chart, on screen and in exported figures (always on white, in the
palette's light variant). It never changes the colours that mean something:
the red threshold, rejected peaks, artefact types, noise zones, arrhythmia
types and wave identities. Every palette colour keeps a contrast of at
least 3:1 with the plot (darkened or lightened a little where needed).
**Apply** tries it; **Save as Default** keeps it for the next launch.

Before a recording is open, every empty figure says so (*Open a recording
to start*); once it is open but before the R peaks are found, *Find the R
peaks first*; after that, each figure names the button that fills it.

There is no sidebar: every tab gets the full width. Click the **file chip**
(file · channel · rate · subject; a long file name is cut in its middle,
`bench…mat`, and shown whole with its folder on hover) to open the
**Recording sheet**: channel
(with the list of the file's channels), sampling rate and where it came
from, Subject ID, Project, crop start / end, notes and the session status.
Esc or a click outside closes it, like every menu and popover. The **▾**
beside **Open** lists the recent files, then "All recent recordings…".

The **status bar** along the bottom edge of the window says what just
happened (green: done; orange: needs your attention; red: an error); hover a
message cut short to read it whole. Explanations you only need once (how to
read a plot, what a mark or a severity means) sit behind the small **?**
buttons next to the views they concern.

**On a Mac.** The shortcuts are ⌘O, ⌘S, ⌘R, ⌘E, ⇧⌘E, ⌘Z and ⇧⌘Z where this
guide says Ctrl (Ctrl works too); Compare segments stays Ctrl+M. A right-click
is a two-finger click or Ctrl+click. Two fingers up or down on a plot zoom it
like the mouse wheel; Option+click puts a zoomed tachogram or Poincaré back as
drawn, like the middle button.

---

## Loading a recording

Click **Open** and pick a Spike2 `.smr` file or a MATLAB `.mat` file —
legacy v5/v6 or v7.3/HDF5 (Spike2 exports), both are handled automatically,
including sampling-rate detection. No channel name is assumed: the app
reads the file's channels and opens the one that looks most like an ECG at
once (the status line says which). Not the right one? **Open ▾ > Change
channel…** lists the channels of the open file (with their rate and
duration; the others are greyed out with the reason: an empty input that
only shows a few ADC steps of noise, a flat channel, under 5 s) and loads
the one you pick. The list is shown at opening only when no channel looks
like an ECG; a file with a single analysable channel takes it, and a
restored session keeps its own channel. A recording moved, renamed or copied
is still offered its session, with the place it was saved from; **Save
Session** then keeps one for the new place. The window that lists the channels
also asks for the recording's experiment; when the channel opens by itself,
the experiment is asked alone. The
**Recording sheet** (click the file chip in the header) shows the channel
and sampling rate, with where it came from. The rate is read from the file.
When the file does not give it (some .mat files), a window asks for it
before anything is computed, and shows the recording duration it makes: the
rate of the file opened before is never reused. A rate entered by hand is
stated in the exports (*Sampling rate source*). A session saved by an older
version from such a file is restored with a warning: its rate was never
confirmed, and **Detect Peaks** asks for it. **Choose…** beside Channel
also loads another channel of the open file. The **Filters** chip of the Signal & Detection bar
controls whether detection
runs on the raw signal or a bandpass/notch version (leave **Signal
cleaning** on *none*: the others are made for human ECG) — see
[Reading the Detection view](#reading-the-detection-view) for what that
choice does to the display.

Opening a file immediately shows the raw trace with no processing. Nothing
is filtered, detected, or analyzed until you click **Detect Peaks**.

**Subject and sex from the file name.** Opening a file fills **Subject ID**
and **Sex** (M / F, beside it in the Recording sheet) from its name:
"Stim BNST - 1146 F.smr" gives 1146 and F, "Baseline_STIM_BNST_206.mat" gives
206 and no sex. The sex is a standalone M or F (separated by a space, _ or -,
or glued to the number: "1146F", "F1146", "M_206"; never a letter of a word
such as the F of "FIELD"; a lower case m after a number, as in "10 m", is
read as minutes). The subject is the number right before (else after) that
M / F, but not one glued to a word ("Ch6_F" and "Exp4_F" are a channel and an
experiment); otherwise the last number of two digits or more that is not a
date or a time (2026-11-19, 20261119, 173903), preferring one without a unit
("100Hz", "10 min"). Each field is filled only while it holds what the app
put there (empty, the "subject_01" placeholder, or the value read from the
previous file's name, which the next file replaces or clears): a value you
typed is never replaced (the status line says so when the file name points to
another animal), and a saved session restores its own. A session saved by an
older version may hold the channel's digits as subject (2066 for channel
"Baseline_STIM_BNST_206_Ch6"); the file name's subject replaces that value. The sex goes to the group table (column *sex*) and its exports
(Excel report: *Rows checked* and *Paired values*; Prism: row titles
"1146 (F)" and the animals by sex in the project notes); the statistics still
use every animal, whatever its sex.

---

## R-peak detection

<img src="screenshots/01_detection_overview.png" width="800" alt="Signal &amp; Detection tab overview">

Click **Detect Peaks** to run the selected detection method (**Method**
dropdown in the detection bar at the top of Signal & Detection —
Auto/NeuroKit2, Savitzky-Golay + derivative,
continuous wavelet transform, envelope-max, Pan-Tompkins with mouse
settings, or your own trained ML
detector) over the whole recording. The detail plot shows the signal for
the current time window, with accepted peaks marked in green and the
active amplitude threshold as a dashed red line — drag the **Threshold**
slider of the same bar (or type an exact value) to tighten or loosen
detection without re-running the whole pipeline. **Min / Max RR** sit beside
it; **?** at the end of the bar explains the methods and shows the
threshold's current normalised amplitude.
The threshold is a fraction of the typical beat's prominence in the
surrounding 30 s, so the same value works from ~250 to 800 bpm (before 6.3.0,
recordings below ~450 bpm could get a peak on the noise between beats).

<img src="screenshots/02_detection_zoom_normal.png" width="800" alt="Signal &amp; Detection tab zoomed on a normal-rhythm window">

Use the navigation bar above the plot (◀◀ / ◀ / ▶ / ▶▶, or type a time and
click **Go**) to move through the recording, and the **Window** field to
widen or narrow how many seconds are visible at once. If a peak is
missed or a false one is added, **Edit Peaks** switches into manual
edit mode — click near a peak to remove it, or in empty space (with
**Free Placement** on) to add one — with full undo/redo. Under the mouse, a
diamond shows where a click would put a peak and its time (orange: it would
replace a peak nearby); it follows the mouse without redrawing the plot.

**Noisy stretches.** Where the trace is too noisy to trust (movement,
electrode contact), switch on **Mark Noise** (beside Free Placement; it turns
Edit mode on) and drag over the stretch: it is shaded grey and hatched. Every
RR interval touching it is left out of heart rate and HRV, as an interval
across a removed beat is — so beats missed in the noise do not read as a
slower heart rate. Right-click a noisy region to remove it; the **Noise** chip
of the detection bar lists them all (add, edit, delete by times); **Ctrl+Z**
undoes the last noisy-region change. Results computed before show as out of
date: run **Analyze** again. Noisy regions are saved with the session. The
frequency HRV (LF / HF) is computed on the stretches between noisy regions
and averaged, never interpolated across them ([Methods](METHODS.md#hrv-analysis)).

**Missed beats.** An interval where the detection missed a beat (about twice
the usual one, with an R wave in the middle) is left out of heart rate and HRV
by itself, and the RR-excluded line counts it (*across missed beats*). Real
pauses and bradycardias, with no R wave inside, stay in. **Review artifacts**
lists these places: *add* puts the beat back, *keep* states that the interval
is a real one and brings it back into the results.

**Stimulation pulses.** In a Spike2 file with a STIM channel, **Detect Peaks**
first takes each pulse out of the trace, so that the beats under the
stimulation are found; the status line says how many pulses were subtracted.
The raw trace stays as recorded: switch **Filters › Show raw signal** off to see
the one the peaks were found on. To detect on the trace as recorded, switch it
off in **Parameters › Stimulation**; the choice is kept. A session already saved
keeps its peaks until you click Detect Peaks ([Methods](METHODS.md#hrv-analysis)).

**Stimulation artifacts.** Under electrical stimulation, some pulses are taken
for beats and the heart rate reads too high. Switch on **Filters › Remove
stimulation artifacts**, then click **Detect Peaks**: the peaks on a pulse of
the file's STIM channels that do not look like a beat are dropped, and the
status line says how many. Off by default; it needs a Spike2 file with its STIM
channels, and Filtering off ([Methods](METHODS.md#hrv-analysis)).

**Missing samples.** A file may hold missing samples (NaN or infinite values:
a logger pause, a lost packet, an export with gaps). They are found at load
and each gap becomes a noisy region of its own, note *Missing samples*, 50 ms
wider than the gap on each side; the status line says how many gaps and how
much time ("1 gap of missing samples (1 s), marked as noise"), in orange. The
filters need a continuous trace, so the gap is bridged by a straight line, but
only for them: no R peak is taken from the bridge or its margins, every RR
interval across it is left out of heart rate and HRV, and the Breathing tab
looks for no breath there. Before 6.3.0 such a file gave no peak at all. The
automatic regions can be removed like any other (at your own risk); they are
renewed at each Detect Peaks, the ones marked by hand stay.

The **Signal quality** panel on the right of the plot says what hinders
reading the R peaks:

- **Background noise**: what changes from one beat to the next between the
  waves, in % of the R height. Lower is better.
- **Artifacts**: how many times something above half the R height shows up
  between two beats (a spike, a burst of noise), and the time they touch.
- **Missed beats?**: RR intervals much longer than those around them.
  This is about the detection, not the signal: a clean trace can have many
  with one Method and none with another. A true pause looks the same.

**Places to check** lists them all: click one to see it on the trace, where
artifacts are shaded in orange. When its peaks are right, **✓ Checked** (or
Space in the list) ticks it, turns its band green and shows the next one; the
title counts those left. A tick changes no result and is saved with the
session; Detect Peaks clears them. To leave a place out of heart rate and HRV,
use **Mark Noise**: it then leaves the list. Noisy regions and gaps are left out. The
values follow the peaks, before and after Analyze; definitions are in
[METHODS](METHODS.md#signal-quality).
Heart rate, RR and HRV (SDNN / RMSSD / pNN6)
are on **Rhythm & HRV** and **Report**. Under the list,
**Review artifacts** and **Check agreement** share one row, then
**Auto-correct artifacts on Analyze all**; at the bottom, the **ML DETECTOR**
section (see [ML R-peak detector](#ml-r-peak-detector) below). On a short
window the panel drops the list (its title then reads "taller window
needed"); it comes back when the window is taller. Excluding, adding,
or undoing a peak clears the HRV numbers immediately (they'd otherwise
be describing beats that no longer match what's on screen) — click
**Analyze all** again to recompute them from the corrected peaks.

### ML R-peak detector

The ML Detector learns what an R-peak looks like from your own recordings:
the **training examples** are recordings whose peaks you detected with
another method and corrected. Its controls sit at the bottom of the
**Signal quality** panel, in the **ML DETECTOR** section, whatever the
Method — the examples are prepared with the other methods, before any model
exists. The section is collapsed by default (one row, so the list of places
keeps their room on a small screen): click its header **ML DETECTOR ▸** to
open it; it stays as you leave it. Its header always shows a short status
("No model yet · 2 examples", "Model ready · 7 examples", "Retrain
suggested"); opened, one line under it says what to do next ("Add at least 5
training examples, then Train.") or how good the model is ("Trained on 6 ·
98 % correct on held-out data"). Hover that line, or open **Train model…**,
for the full status, for example *"7 training examples · model trained on 6
(98 % of candidate peaks classified correctly on held-out data) · retrain
suggested: 1 new or updated example"*. Hover a control for a one-sentence
explanation (a small floating tooltip).

1. Open a recording, detect its peaks with another method (SG + Derivative,
   Wavelet…) and correct them (**Edit Peaks**, **Review artifacts**).
2. Click **Add recording to training examples**. The corrected peaks are
   cached right away (no session save needed). The button then reads
   **✓ In training examples — Remove**; click it to take the recording out
   (after a confirmation). If you edit the peaks after adding the recording,
   it offers **↻ Update example (peaks edited)** (with a separate
   **Remove**). With no peaks yet the button is disabled and says why.
3. Repeat for at least 5 recordings, from different animals / sessions.
4. Click **Train model…**. The dialog repeats these steps, lists the training
   examples (file name, date added, number of peaks, mean rate) with a
   **Remove** button on each, and trains: at least 2 examples are required
   (one is held out to check the model), 5 or more are recommended. The
   result is given in plain words — the share of candidate peaks classified
   correctly on the recordings kept aside, the share of your R-peaks found,
   and the share of its peaks that were real — and compared with the previous
   model.
5. For new recordings choose **Method = ML Detector**, and check its peaks
   with **Check agreement**.

Choosing Method = ML Detector before a model is trained opens the section,
whose status line then says what to do (choose another Method, detect and
correct the peaks, add the recording, train with 5 or more examples); the
status bar points at it. **Detect Peaks** then finds no peaks and opens the
section again, instead of failing silently.

While another operation runs (adding or updating an example, Save Session),
the example buttons wait and the training dialog's Remove and Train say so:
that operation could otherwise write back an example you just removed.

**Save Session** does not add or remove training examples. For a recording
that already is one, it refreshes the example when its peaks were edited
since it was added, so the example keeps matching the saved peaks. Retrain
the model after adding, updating or removing examples (the status suggests
it).

---

## Reading the Detection view

The detail plot always shows two traces, layered on top of each other:

- The **primary trace** (solid) — whichever of raw/filtered you have
  selected via the Filters popover's "Show raw signal" toggle.
- A **ghost trace** (faint, 20% opacity) — the other one, so the effect
  of filtering is always visible even when you're focused on the raw
  view.

**Blue is raw, purple is filtered** — a fixed color convention across the
whole app, so you can tell at a glance which one you're looking at
without reading the label. Green dots are accepted peaks; a red dashed
line is the active detection threshold.

<img src="screenshots/03_detection_zoom_bradycardia.png" width="800" alt="Detection view zoomed on 246–250 s: a noise burst and an isolated premature beat">

The screenshot above is zoomed on 246–250 s of the same recording: a
burst of noise near 248 s and
an isolated premature beat at 247.7 s, visible as the short RR followed by a
longer one in the RR / HR traces below. Premature beats, pauses and
brady- / tachycardia runs are what the [Events](#abnormal-events) tab
classifies automatically across the whole recording, so you don't have to
spot them by scrolling through manually.

---

## HRV analysis

Click **Analyze all** in the header (or Ctrl+R) to compute every module of the
recording, one after the other, in the background: the core analysis with
Frequency and Non-linear HRV, the epochs, the Autonomic indices, Morphology &
intervals, Events (after the intervals: the classification uses the PR
intervals) and Breathing. The tab you are on stays shown; the status line says
which step runs ("Analyze all — 4/6 Intervals…") and ends with what is up to
date ("Analyze all — 6/6 up to date (34 s)"), or which step could not be
computed and why to look at its tab and the log. A step that fails does not
stop the others; a step already up to date for these peaks is not computed
again. While the chain runs the button reads **Stop**: it stops after the step
under way, whose result is kept. Opening another recording stops it too.

About 55 s for 30 min at 600 bpm, most of it the intervals; to leave
**Morphology & intervals** or **Breathing** (experimental) out of it, use
⋯ › **Parameters…** › *Analyze all includes* (kept between sessions). Each tab
keeps its own button to compute it alone.

While Frequency and Non-linear are still running, Rhythm & HRV and the Report
tab say **computing**, and an export first asks whether to wait: if you go on,
the Excel Cover, the Prism notes, the PDF footer and the text report name what
is missing.

**Rhythm & HRV** is one scrolling page: the tachogram has the full width, the
Poincaré diagram and the multiscale entropy have their own card below it.
**Time course** holds Epochs, Sliding (the former Rolling) and Autonomic under one
selector; Autonomic is a scrolling page with the **Event-locked** means (computed
from the Autonomic indices) below the indices. Both have a section of their own below.

### Rhythm & HRV: key values, tachogram and Poincaré

<img src="screenshots/04_rhythm_hrv.png" width="800" alt="Rhythm &amp; HRV tab, top of the page">

Six key values on top, then a tachogram of every RR interval and instantaneous
heart rate across the recording, with automatic spike detection (sudden acceleration/
deceleration) and click-to-navigate — click a point here and the
Signal & Detection tab jumps straight to that moment. The Poincaré scatter with its
SD1/SD2 ellipse sits next to it.

### Rhythm & HRV: metrics and spectrum

<img src="screenshots/05_rhythm_metrics.png" width="800" alt="Rhythm &amp; HRV tab, metric table and power spectrum">

The metric table gives each value with its unit and what it was computed on.
**Show all NeuroKit metrics** adds the extra metrics (SDANN, TINN, HTI...) to the
table and opens the raw NeuroKit tables at the bottom of the page, one under the
other, each with its **Copy table**. No protocol-specific reference-range status
markers are shown.

Next to the table, a Welch power spectral density plot with mouse-specific VLF/LF/HF band
shading (not the human 0.04–0.15/0.15–0.4 Hz convention).
**Bands** chooses the VLF / LF / HF limits. *LF 0.15–1.5 Hz* (default) and
*LF 0.4–1.5 Hz* differ only in where LF starts, as articles on mice use both;
HF stays 1.5–5 Hz. *Behar 2018 mouse (measured)* uses LF 0.152–1.24 Hz and
HF 1.24–3.47 Hz: the only limits fitted to real mouse RR spectra (8 conscious
C57BL/6 mice) instead of taken from articles, so they are the ones to cite —
but they move HF as well, so its values are not comparable with the other two.
Changing it recomputes nothing by itself: what was computed with
the other band reads out of date until it is run again, and the exports state the bands.
Do not compare values computed with different bands. From 0.15 Hz, use windows of about
35 s or more. A session keeps its choice.

The plotted spectrum **is** the one the numbers come from: the valid RR
intervals are resampled at 20 Hz (cubic spline on their true times), Welch's
method is applied (Hann window, 75 % overlap, ≈0.02 Hz resolution), and
VLF / LF / HF are the integrals of that curve over the shaded bands —
**absolute powers in ms²**. LFn / HFn are Task Force normalised units,
LF or HF / (LF + HF), shown ×100 as n.u.; LF/HF = LF / HF; the HF peak gives
the respiration estimate. Sliding and Compare Segments use the same
estimator. Earlier versions took VLF/LF/HF from a different, max-normalised
NeuroKit spectrum (arbitrary units, mislabelled n.u.) and LFn / HFn as a
share of a total power that included VLF and 5–20 Hz: re-run Frequency HRV
on older sessions. Until then such a result is labelled **legacy NeuroKit
spectrum** (VLF / LF / HF in arbitrary units, LFn / HFn as % of total
power) in the Frequency table, the Report, the PDF, the Excel Cover and
HRV_Frequency sheets and Prism, and the PSD title flags it. In the raw
**HRV_Frequency** sheet each header carries its unit — `HRV_LF (ms²)`,
`HRV_LFn (fraction of LF+HF)` (a fraction; ×100 gives the n.u. shown
elsewhere), `HRV_LFpeak (Hz)`.

### Rhythm & HRV: non-linear details, asymmetry and distribution

<img src="screenshots/06_rhythm_nonlinear.png" width="800" alt="Rhythm &amp; HRV tab, non-linear details, RR asymmetry and RR distribution">

Sample entropy, DFA, and a multiscale entropy (MSEn) curve across coarse-graining
scales, then RR asymmetry and the distribution of the valid RR intervals.

**DFA α1 / α2** (and the multifractal DFA indices) are computed only when you
click **Compute DFA**: NeuroKit's method fits every window size from 12 beats
to a tenth of the recording, so its time grows with the square of the
recording length (about 5 s for an hour, 1 min for 4 h, 40 min for 24 h;
the app asks first when it is over a minute). Analyze or Recompute Non-linear
clears it; the status line and the Excel Cover sheet say when it was not
computed.

Poincaré SD1/SD2, DFA α1/α2 and the asymmetry / fragmentation indices use
**every valid beat of the analysis window**. Only the slow entropy block
(SampEn, ApEn, FuzzyEn, MSE, CD, …) is capped for runtime, to **Entropy cap
(RR)** valid intervals (default 2000; 0 = no cap; a negative entry is
rejected and reset to 2000). The block used is the
contiguous stretch with the fewest excluded intervals, and its size and time
span are shown in the status line ("entropy from 2,000 of 9,000 RR
(100–340 s)"), on the MSE curve, in the text report and on the Excel Cover
sheet. Earlier versions silently computed every non-linear metric on the
first 1000 beats.

### When a view computes itself (Time course and the Compute buttons)

One rule across the tabs. What takes under a second is computed without a
click: with **Compute automatically** on (beside the Time course mode
buttons, on by default), showing **Epochs**, **Sliding** or **Autonomic**
computes it when it is missing or out of date, once the core analysis is
done (about 0.5 s and 0.2 s on 30 min of recording). Sliding waits for its
button when LF / HF (n.u.) is ticked: a power spectrum per window is slow.
A core analysis run alone is followed by the epochs; inside **Analyze all**
its own Epochs step does it. Everything slower keeps its button —
**Measure intervals**, **Classify events**, **Find breaths**, **Recompute
Frequency / Non-linear**, **Compute event-locked** — and each Compute button
is followed by the state of what it computes, with the tab bar's signs:
● up to date, ◆ out of date, ○ not computed, ◐ computing. Switch Compute
automatically off to compute only on a click; a session keeps the choice.

### Epochs (Time course)

<img src="screenshots/08_time_epochs.png" width="800" alt="Time course tab, Epochs">

Fixed-window HRV trends, with low-beat-count windows visually flagged so
a noisy stretch doesn't get read as a real physiological change. Annotations are
drawn on every panel.

Epochs and Sliding share their metrics, their low-confidence rule (hollow points) and
their layout, but keep two separate compute loops: the mockup's "same engine" is not
done, because merging them would change values (a window with a single successive
pair gives a different RMSSD in each, see
`tests/ui/test_epoch_sliding_characterisation.py`).

### Sliding (Time course)

<img src="screenshots/09_time_sliding.png" width="800" alt="Time course tab, Sliding">

Sliding-window HRV trends with a results table under the plot —
useful for watching a metric drift continuously rather than in discrete
epochs. The **Article-style Poincare** options, ticked in the Autonomic mode and
computed here, add time-resolved CCD,
SD1 and SD2 using Ledoit–Wolf shrinkage covariance. Set **Window** to 3 s
and **Step** to 1 s to explore the temporal scale used in the rat study;
also compare longer windows, because a 3 s mouse window can contain too
few RR pairs at lower heart rates. Values are only reported when at least
10 consecutive, physiologically valid RR pairs are available in a window.
These Ledoit–Wolf measurements are not the article's CSI / CPI indices and
should not be read as sympathetic or parasympathetic measurements; for the
article's method (one window per beat, CSI / CPI), use the **Autonomic**
mode — see
[Autonomic indices](#autonomic-indices-csi--cpi--candia-rivera-et-al-2025).

### One definition per metric

- **Mean HR** = 60000 / mean NN in every view and export. HR SD and
  min / max HR describe the instantaneous HR 60000 / RRᵢ: the sample SD
  (n − 1) and the **2nd / 98th percentiles** (robust to a stray missed or
  extra beat), identical in the Report, KPI bar, Excel ("HR range") and
  Compare Segments. (Earlier versions sometimes averaged the instantaneous
  HR, which reads 0.1–1 bpm higher; Compare Segments showed the absolute
  min / max and the earlier report a population SD.) When an older session is
  restored, its mean HR, HR SD and range are recomputed from the saved
  valid RR intervals, and the status bar says so.
- **Poincaré SD1 / SD2** = SD of (RRᵢ − RRᵢ₊₁)/√2 and of (RRᵢ + RRᵢ₊₁)/√2
  over successive pairs of adjacent valid intervals — the same function in
  Non-linear, Sliding, Compare Segments and the Report. **SD1 LW / SD2 LW**
  (Sliding) and the Autonomic methods are named variants with other
  covariance estimators.

### Compare segments (Ctrl+M)

A tab of its own, after Time course; Ctrl+M or **Compare segments →** (Time
course > Autonomic, Event-locked part) opens it. It is built for the recording and
its peaks: the windows you typed stay while they do not change, and it is rebuilt
when a new file is opened or the peaks are edited.

**Segments.** 1 to 6 windows (label, from, to; **＋ Add segment**, ✕ to remove).
**▲ / ▼** move a segment up or down: the table, the plots, the comparison text
and the exports follow that order (the comparison shown is reordered at once,
not recomputed; the reference segment stays the reference). Click a segment's
coloured square **■** to choose its colour: one of the six colours of the chart
palette, **Other colour…** or **Automatic** (by its place). Its colour follows
in the table, the tachograms, the Poincaré plots, the saved figures and the
group Poincaré; a moved segment keeps its colour. Save Session keeps the order
and the colours.
The first is the reference: the table gives each metric of every segment with
its Δ % against the first, and the HR block comparison is each segment against
the first. The table is cut into metric families, each under its header (Heart
rate, HRV time domain, HRV frequency domain, HRV non-linear); the Excel
*Comparison* sheet has a **Family** column after Metric (the CSV, the clipboard
and the Prism tables keep their layout and titles).

The windows are always typed: the tab no longer has a "Windows around an
event" card (event, templates, artefact margin). Type the same windows and
labels for every animal so the group table lines up.

**Stim at, Stim from and Configuration.** A configuration keeps the rows as
offsets from the stimulus: type its time in **Stim at (s)**, or pick it in
**Stim from a marker**, which lists the recording's annotations (each occurrence of
a label: *Stim #1*, *Stim #2*…) and the Spike2 marker trains. **Save as…**
stores the rows relative to that time. When the time was picked in
**Stim from**, the configuration also remembers *how* it was found (for
example the 1st *Stim* annotation, labels compared without case): in the next
recording, choosing the configuration (or opening the tab with it chosen)
fills **Stim at** from that recording's own *Stim* annotation, and **Apply**
places the windows there. If the recording has no such annotation, a message
says so and you type Stim at. A time typed by hand saves no rule.

**Quality of each segment**, shown on its row after ▶ Compare and in the
export's *Quality* sheet: valid RR covering < 80 % of the window, < 200
Poincaré pairs, a duration other than that of the segment it is compared with
(> 2 %), abrupt RR jumps (> 20 % of
the median RR in more than 0.5 % of the pairs), and an SD1 more than 1.5× its
value without the 2 % most extreme pairs — a few missed or extra beats drive
it: check the peaks before using that segment.

**RR tachograms / HR tachograms / Breathing / Poincaré** switches the plot
(HR = 60000 / RR, in bpm, laid out like the RR ones; **Figures…** saves both).
**Breathing** draws each segment's breathing rate the same way: each breath's
rate faint, the running median of 9 breaths in the segment's colour, its mean
dashed, the breaths in noise on the Breathing tab left out. It needs the
breaths found on the current peaks (open the Breathing tab once); **Figures…**
then also saves it (*_breathing*). The tachograms are
drawn one after the other on one plot, in the order of the rows (Pre then Post, a dashed
line between them, each labelled with its name and window, its mean RR as a
dashed line), except when **Δ %
against:** is *Pairs (2 vs 1, 4 vs 3, 6 vs 5)*: each pair then gets its own
panel ("Post Stim 1min vs Pre Stim 1min"; an odd last segment alone), so
windows of different pairs and durations are never drawn together; the panels
share one RR scale (the Y-scale bar and the wheel zoom act on all of them),
and **Figures…** follows the same layout. The Y range is fitted to 99 % of the
values (a missed beat or an artifact no longer squashes the rest): points
beyond it are counted in the corner ("1 point off scale"), and the Y-scale
bar's **Auto** shows every point. Zooming (wheel or Y-scale bar) keeps the
panels' size. While you scroll a page with the wheel, a plot that comes under
the pointer does not stop the scroll: it zooms once the wheel has rested
(0.4 s). The Poincaré view draws the
segments side by side on the same square axes (identity line, centre, SD1 / SD2
ellipse; only successive valid pairs; at 1 kHz the points are jittered ± half a
sample for display only). **Export** (the Results card, once ▶ Compare has run): **Excel…** writes a
workbook (Comparison with Δ % against the first segment, Quality, Summary with
the windows and bands, Blocks, then the RR series and Poincaré pairs
of each segment), or the metric table alone as **.csv**; **Prism…** a GraphPad
file (the metric table, one table per metric, the HR block means, the RR
series and Poincaré pairs, the windows and quality in the project notes), or
fills a Prism template (see *GraphPad Prism: tables and templates* below);
**Copy table** puts the metric table on the clipboard for Excel or Prism;
**Figures…** saves the tachograms and the Poincaré plots (300 dpi PNG, or vector
PDF / SVG). The Report tab's Excel, ZIP and Prism exports include the last
comparison too ("Seg …" sheets, "Segments — …" tables), as long as the
recording and its peaks are those it was computed on. **Add to group table…** adds this recording to an
.xlsx with one row per recording (subject, sex, file, template — empty now, then per segment its
times, valid RR %, pairs, QC and every metric, columns named after the segment
labels; the same recording again replaces its row): use the same windows and
labels for every animal and the columns line up for a paired test (2 segments: Wilcoxon
matched-pairs or paired t) or a repeated-measures one (Friedman / RM ANOVA).

**Group — all animals**: the tests across animals are in the **Group** tab
(below). The card draws the **group Poincaré** of one pair A → B for the group table
the Group tab uses (else the last one you added to): one thin ellipse per animal
(centre = its mean RR, half-axes SD2 / SD1), the group mean thick, and one line per
animal for HR, SD1 and SD2. The pair is the Group tab's, else this comparison's
reference vs the first segment compared with it; change it with the two lists. Unticked
animals and, when the Group tab leaves them out, the rows to check are not drawn; the
line beside the lists gives n and the table, or why nothing can be drawn. **Figure…**
saves it (300 dpi PNG, or vector PDF / SVG).

Click **▶ Compare**: the table shows every metric for every segment, with the same definitions
as the main panels. Each segment is also cut into **non-overlapping blocks**
of **Block (s)** seconds (default 10 s; a block is used when valid RR
intervals cover at least half of it): the table gives the HR block mean and
SD and the number of blocks of each segment, and a small line under the
results gives, for each comparison, a Mann-Whitney p on the block means and
the number of blocks, **descriptive only** (≥ 3 blocks per segment).
Two stretches of one recording are not independent samples — the
experimental unit is the animal — so do not report this p as a group
effect: compare per-animal values across animals with the Event-locked
statistics / cohort tools. The Excel export adds a **Blocks** sheet (one row
per block) and the note. Earlier versions ran a Mann-Whitney U test on the
beat-level RR intervals (hundreds of autocorrelated values), which made
almost any two segments "significant".

### GraphPad Prism: tables and templates

Both **Prism…** buttons (the Results card: this recording; the Group tab: the
group table) write **one Column table per metric**, titled as in the
comparison table ("SDNN (ms)"): one row per animal (row titles = subjects, with the sex when known: "1146 (F)"), one
column per segment, named by its label. That is the layout of a paired t /
Wilcoxon / RM ANOVA and of a before-after or bars-and-points graph. In Pairs
mode (Results card, *Δ % against: Pairs*) and in *All pairs* (Group tab) it is
one table per pair and metric instead, the reference first:
"SDNN (ms) · Post Stim 1min vs Pre Stim 1min" — with the tags,
"(B vs A)", when segments share a label. The same protocol gives the same
titles in every file. With only 2 segments a recording's tables are always
"SDNN (ms)" (all segments), even in Pairs mode: to fill a template made from
such an export with the group, use the Group tab's *One pair* mode, whose
tables have the same titles (*All pairs* gives "SDNN (ms) · B vs A"). The recording's export also keeps its comparison table,
HR block means, RR series and Poincaré pairs.

**Grouped tables (Group tab).** With two groups (or two conditions) or more,
the Group tab's Prism export also writes, per metric, a **Grouped** table
titled "SDNN (ms) · Grouped": one row per segment, one data set per group,
one subcolumn per animal (titled by the animal; a smaller group's extra
subcolumns stay blank). In *All vs reference* with Δ %, a second one gives the
Δ % of each segment (no reference row); *By: Condition* gives
"SDNN (ms) · by condition · Grouped", each animal in the same subcolumn in
every condition; the time course gives one with a row per time bin. In Prism:
**Analyze > Two-way ANOVA** (or the mixed-effects model when values are
missing); for groups choose *Each row represents a different time point, so
matched values are stacked into a subcolumn*, for conditions *Repeated
measures by both factors*. The file's notes repeat this.

**New Prism file…** writes a fresh .pzfx. **Fill a Prism template…** pours the
new data into graphs and tests you made once:

1. Export once (**Prism… > New Prism file…**) and open the file in Prism.
2. Make your graphs (before-after, bars and points…) and analyses (paired t,
   Wilcoxon, RM ANOVA) on its tables. You can delete the tables you do not
   need, but each fill adds them back at the end as plain tables (no graph).
3. **File > Save As > Prism XML (.pzfx)** — a .prism file (Prism 10 and
   later) cannot be read: the app asks for the .pzfx.
4. Next time: **Prism… > Fill a Prism template…**, choose that .pzfx, then
   where to save (default: *<name>_<template>.pzfx* next to it; the template
   itself is never overwritten). The app remembers the last template.
5. To skip the menu and the template choice, tick **One click: Prism… fills
   <template> directly** at the bottom of the Prism… menu: a click on
   **Prism…** then pours the data into your last template at once and only
   asks where to save. Right-click **Prism…** (Ctrl-click on a Mac) for the
   menu again: a new file, another template, or untick *One click*.

Each template table whose title matches one of the tables (case and spacing
do not count) gets the new rows and columns: columns are matched by title,
else by position (the template's titles and column widths are kept); an extra
segment becomes an extra column, a template column without data is emptied,
not removed (X values too, Prism's *XAdvancedColumn* copy included). Tables
the template does not have are added at the end (no graph). A template table
the app makes but has no data for this time (a pair whose animals were all
left out, a recording's Comparison / RR / Poincaré table filled from the
group) is **emptied** — never left with the previous animals — and the status
turns orange to say so; any other template table (your own) is left as it
was. A template that is not valid XML is refused: open it in Prism and save
it again as .pzfx. Everything else — graphs,
analyses, layouts, your info sheets — is copied as it is: Prism redraws the
graphs and recomputes the tests when it opens the file. The status line and
the project notes (sheet *ECG Analysis export*) say what was filled, added or
left alone.

### Group tab: all the animals of an experiment

The **Group** tab compares the animals of one experiment. It works on a **group
table**, not the recording open, so it works with no recording loaded. Nothing
is opened at start-up. The *Group table* card has three rows: **Start from**
(where the group comes from), **Add to it** (more lines for the table open) and
**Table** (Reload, Save as Excel… where you choose, Close). The group starts
from one of three sources:

- **Open Excel…**: a group table (.xlsx) made before;
- **Choose recordings…**: tick saved sessions one by one, whatever their
  experiment (a filter narrows the list). They are read without opening the
  files, as From an experiment… reads them, with the same *Segments* choice
  (each session's own rows, or one configuration for every mouse). A table
  already open gets them; else they make a new table held in memory;
- **From an experiment…**: every saved session of an experiment (the one
  chosen when each recording was opened: the *Project* field of the
  Recording sheet; the experiments of this computer come first), the group
  comparison of its mice without reopening the files and without an
  Excel file: whole-recording metrics, time course, annotations and
  event-locked results; a session saved before Analyze is listed as left out.
  The table is held in memory (*not saved*): **Save as Excel…** keeps it.
  **Segments** in the same dialog fills the *Group* sheet too, one row per
  recording: *As saved in each session* uses the rows of Compare segments
  saved with each session, or choose a **configuration** to place its windows
  at each session's stim (its annotation when the configuration remembers one,
  e.g. the 1st *Stim* annotation; else the Stim at saved with the session).
  The segments are computed on the beats the session kept (Analyze), with the
  frequency bands it used. A list then shows, for each recording,
  where its windows come from, or why it has none, and a window beyond the
  analysed beats. The breathing of the segments is not added this way (add
  that recording from Compare segments).

**Add segment files…** adds the Compare segments result of each mouse,
exported as Excel (Compare segments › Excel…, or the *Seg* sheets of the main
export): one line per file in the *Group* sheet. Their windows are checked
against the segments already in the table (else the first file): the same
segments in the same order, as long, and as far apart (the windows of a
configuration placed at each mouse's stim start at other times, but keep
those). A file whose windows differ is added all the same and listed with what
differs; a workbook that holds no comparison is left out, with why.

**✕** at the end of an animal's line removes it from the table (every sheet);
**✕ Close** closes the table (the Excel file is kept as it is).

**Filling the table.** For the segments, or one recording at a time, open it,
run what you need, then click
**Add open recording…** (Group tab) or **Add to group table…** (Compare
segments). Both write the same table:

| Sheet | What | Comes from |
|-------|------|------------|
| Animals | subject, sex, group, use, file | the Recording sheet (sex from the file name), the Group tab |
| Group | the segments, one row per recording | Compare segments (the last comparison), From an experiment…, Choose recordings… or Add segment files… |
| Whole | every metric of the analysed window | Analyze |
| TimeCourse | the valid RR summed in 5 s bins, laid out from the recording start and, over −2 h to +4 h around it, from each named annotation | Analyze |
| Annotations | label and start of each annotation | the annotations (the stimulation) |
| Events | pre / post / Δ of each event-locked metric | Time course › Autonomic › Event-locked, saved to the registry |

Adding a recording again replaces its lines (its group and *use* are kept). A
table made before (Group sheet only) still opens.

**Animals.** One line per recording: tick *Use* to keep it, type or pick its
**Group** (Control, CNO…), correct its **Sex**. Changes are saved in the
Excel file at once (close it in Excel first); a table from saved sessions keeps
them in memory until **Save as Excel…**.

**Compare.** *By*: **No groups** (all animals together), **Group**,
**Sex** (an animal without a group or sex is left out, with a note; so are
the unticked ones) or **Condition** (below). The control group (Control, Vehicle, Saline, Sham, WT…)
comes first. Each recording is one animal of the tests: a subject recorded
twice counts twice, and a note names it (its Prism rows and curves are named
*subject (file)*).
*Analysis*:

- **Pre/Post segments**: *One pair* (two segments chosen), *All vs reference*
  (every segment against the reference chosen) or *All pairs* (every
  consecutive pair: B vs A, D vs C…, Holm within each pair; an odd last segment
  is not tested). Each row is checked for the pair (missing segment, quality
  alert, subject on several rows, another template or duration than the group's)
  and, with *Leave out rows to check*, left out; listed either way. The figure
  menu also offers the group **Poincaré** (one ellipse per animal, the group
  mean thick). Within each group,
  Post vs Pre (Wilcoxon signed-rank, paired t beside it, Holm over the metrics);
  between groups, the change Post − Pre (Mann-Whitney for two groups,
  Kruskal-Wallis for more); the mixed ANOVA group × segment.

  **All vs reference** is for three segments or more (Pre Stim / Stim / Post
  Stim): Stim vs Pre Stim and Post Stim vs Pre Stim are both tested. Within
  each group, the **Friedman** test and the one-way **RM ANOVA**
  (Greenhouse-Geisser) over all the segments, on the animals that have every
  one (the others are named; Holm over the metrics), then each segment vs the
  reference (Wilcoxon, paired t in the workbook, Holm over those
  comparisons); between groups, the change of each segment (Mann-Whitney /
  Kruskal-Wallis, Holm over the metrics) and the mixed ANOVA group × segment.
  **Δ % of reference** turns each animal's change into a % of its own
  reference, 100 × (segment − reference) / reference, for the comparisons,
  the between-group tests and the figure (the Friedman / RM ANOVA stay on the
  values; an animal whose reference is not above 0 has no Δ %). The figure
  draws one panel per group, the segments in order, a thin line per animal
  and the group mean ± SEM. Prism gets, per group and metric, one table with
  every segment (Prism: one-way RM ANOVA or Friedman, a before-after graph),
  the Δ % tables with that option, and the change of each segment by group.
- **Time course**: each animal aligned on its own annotation (*Time 0*, the
  first one with that label; a note names the animals with several), cut in
  bins (default 60 s, from −10 to +30 min), HR (60000 / mean RR, as elsewhere
  in the app), RR, SDNN or RMSSD, as the change from the animal's own baseline when
  *Δ from baseline* is ticked. The bins start at the time 0 (…, −60, 0, 60 s…),
  so none straddles it; *from* and *to* are moved to the nearest 5 s mark
  (with a note), and a first or last bin cut short by them is noted. The bin size is a multiple of 5 s: another size is rounded to the
  nearest one (with a note), and a size below 5 s or not a number is refused.
  Per animal, the **baseline** is the mean of its bins before 0 and the **test
  window** value the mean of its bins in the window (0–5 min), so a Δ curve
  averages 0 before the time 0 and the test compares the same kind of value
  as the curve (an SDNN of 1 min bins, not one SDNN over 10 min); with fewer
  than half of those bins valid, the animal has no baseline or window value
  and a note gives how many of its bins have data (left out of the baseline,
  window and Δ means and the tests, so window − baseline = Δ in the
  workbook). The window is the bins centred in it, and the labels show those
  bins (0–5 min with 2 min bins is tested, and labelled, as 0–4 min). A test
  window past *from* / *to*, or starting before 0 (on the baseline), is noted. The figure shows mean ± SEM per
  group (*Each animal* adds a thin line per animal). Tests: the test window
  against the baseline within each group, its change between groups, and the
  mixed ANOVA group × time with the Greenhouse-Geisser correction (on the
  animals with every bin; the others are named; with more bins than animals
  a note suggests larger bins). A bin where valid RR cover
  less than half of it is empty for that animal. The table keeps 5 s sums
  laid out from each named annotation (from 2 h before it to 4 h after), so
  the bins of any multiple of 5 s are exact around the time 0, even when the
  stimulation is not on a 5 s mark. A table made before this (or a recording
  annotated after it was added) is aligned within ±2.5 s only, with a note:
  add those recordings again (**Add open recording…** or **Import a
  project…**) for exact alignment. So is a time course that goes past the
  −2 h / +4 h kept around the annotation, and a recording whose annotation
  bins had to be left out to keep the sheet under Excel's row limit (very
  long recordings with many annotations).
- **Whole recording**: each metric compared between groups (one group:
  descriptive only).
- **Event-locked**: per animal, the mean of its events (all, or one label),
  post vs pre within each group and the change between groups.

**One animal in several conditions** (two drugs, two days: "15 - STIM OPTO
DMX" and "15 - STIM OPTO NA"): type the **Condition** of each recording in
Animals, or click **Conditions from file names** (the words that tell a
mouse's files apart become their conditions; only empty ones are filled,
check them). **By: Condition** pairs each mouse's recordings across the
conditions, the mouse staying the unit. A recording without a condition, a
mouse in one condition only, or two recordings of one mouse in the same
condition are left out, with a note. It works on:

- **Pre/Post segments** (*One pair* or *All vs reference*): within each
  condition, as above (Friedman over the segments, each segment vs the
  reference); between the conditions, each segment's change from the
  reference (or its Δ %), paired by mouse (Wilcoxon signed-rank for two
  conditions, Friedman with paired post-hoc pairs for more; Holm over the
  metrics), and the **RM ANOVA condition × segment** (both within the
  mouse, Greenhouse-Geisser) on the mice with every segment in every
  condition. The figure has one panel per condition.
- **Whole recording**: each metric compared between the conditions,
  paired by mouse; the figure draws one line per mouse across the
  conditions.

**Prism…** writes, one row per mouse: per condition and metric a table with
every segment (Prism: one-way RM ANOVA / Friedman); per segment, a table with
the conditions side by side ("SDNN (ms) · Stim · by condition": paired t /
Wilcoxon, before-after graph); the change from the reference by condition;
for the whole recording, the conditions side by side. The Statistics
workbook's *Per animal* sheet has one row per mouse and a column per metric,
condition and segment. *All pairs*, the time course and the event-locked
results are not analysed by condition yet.

With more than two groups the between-group test is Kruskal-Wallis, followed by
**post-hoc** pairs (Mann-Whitney, Holm over the pairs). Effect sizes: **Hedges'
g** between two groups (the second against the first, the control), shown next
to the p, and **Cohen's dz** within each group (in the workbook).

The **Results** table gives mean ± SEM (n) per group, the p and the Holm p
(green: below 0.05). With several metrics it is cut into metric families, each
under its header (Heart rate, HRV time domain, frequency domain, non-linear,
RR asymmetry, Autonomic, ECG intervals, Abnormal events, Quality, Data
analysed), the metrics in their order inside. The **Data analysed** rows (beats,
duration, blocks used) say how much data each value rests on: they are shown
per group but not tested (no p) and are not counted in the Holm correction,
here and in the Statistics workbook. The table grows to show every row; with all pairs, each pair keeps its own
sections. The metric of the figure is chosen in two steps: the family, then
the metric of that family (the group Poincaré is with SD1 / SD2 under HRV
non-linear); each family remembers the metric last chosen in it, and Up /
Down step through the list of the focused box. With 8 metrics or fewer (All
metrics off) a single list is shown instead, in family order. With n ≤ 5 per group a Wilcoxon cannot go below
2 / 2ⁿ (0.125 at n = 4), nor a Mann-Whitney below 2 / C(n₁ + n₂, n₁) (0.1 for
3 vs 3), and a note says so. With tied values in small groups both p are the
exact permutation p (every arrangement of the animals), not the normal
approximation, so a p is never below the smallest one the note gives. **Excel… (statistics)** saves the
results (in the order of the analysis; the Statistics sheet has a **Family**
column after Metric), every number behind them (means, SEM, n, Welch / one-way ANOVA
beside the rank tests), the ANOVA, the per-animal values and the settings.
With three segments or more in *One pair* or *All pairs*, **Pair / All segments** beside the metric chooses the figure: the pair tested, or every segment of the table in order (a square per group mean ± SEM, a thin line per animal; the default); the tests stay those of the pair(s).
**Figure…** saves the figure shown (300 dpi PNG, PDF or SVG). **Prism…** (new file /
template) writes, per group, one table per metric (one row per animal, Pre and Post or
baseline and window), the changes by group (one column per group), and the time
course as XY tables (time in min, one column per animal); or pours them into
your template (see above).

---

## Autonomic indices (CSI / CPI) — Candia-Rivera et al. 2025

<img src="screenshots/14_time_autonomic.png" width="800" alt="Time course tab, Autonomic">

**Time course > Autonomic** computes time-resolved cardiac sympathetic (CSI) and
parasympathetic (CPI) indices after Candia-Rivera et al., J Physiol 2025
([doi:10.1113/JP288400](https://doi.org/10.1113/JP288400)), following the
authors' MATLAB code
([github.com/diegocandiar/robust_hrv](https://github.com/diegocandiar/robust_hrv)).
It needs only the detected peaks — Analyze is not required — and uses the
analysis window, the **Min / Max RR** bounds of the detection bar and the beats removed
by artifact correction, like every other HRV view. The result records the
analysis window it was computed on: after you change the window, the
status line turns orange ("computed on the analysis window …, now …") until
you press **Compute** again, and so does a change of the entries (e.g. ks /
kp written by the calibration dialog) that is not applied yet.

### What is computed

For every beat, a sliding Poincaré window of **Window (s)** (3 s, the
paper's rat value) holds the RR intervals that ended in the last *T*
seconds. Its successive pairs give **SD1** / **SD2** (square roots of the
eigenvalues of their covariance) and **D** (CCD — the distance of the
ellipse centre to the origin), time-stamped at the window's median time.
The whole-recording SD01 / SD02 / D0 re-centre the series, which are
resampled at 20 Hz, and

- **CSI = D̃ + ks · SD2** — D̃ is D mirrored about its mean, so a shorter
  cycle raises CSI;
- **CPI = D + kp · SD1** — a longer cycle raises CPI.

(The paper's printed equations put the mirrored D on CPI; its code mirrors
it for CSI, as the physiology requires — the app follows the code.)

Excluded RR intervals (outside the bounds, or spanning a removed or missed
beat) are never bridged: Poincaré pairs never straddle them, and a window with fewer
than **Min pairs** valid adjacent pairs (10 by default) is withheld — blank,
and shaded grey on the plot. That floor is the app's addition: the
reference code computes every window, and **Min pairs = 2** reproduces it.
At 3 s, a window holds 10 pairs only above ~200 bpm: for bradycardic or
anaesthetised mice, lower Min pairs or lengthen the window.

### Choosing the covariance method

The **Method** dropdown sets how SD1 / SD2 (and D) are estimated:

- **Robust shrinkage** (default) — Schäfer & Strimmer (2005) shrinkage
  (`robustCovHRV.m`: variances toward their median, correlation toward 0),
  5 % trimmed-mean D. This is what the paper **text** says was used.
- **Rat reference code** — plain covariance with 5 % trimmed-mean D. This
  is what the published rat function `compute_CSI_CVI_rat.m` actually runs
  (its call to the robust estimator is commented out). The paper and its
  code therefore disagree; both are offered and the one used is recorded
  with every result and export.
- **Exact** / **Approximate** — the two other variants of
  `compute_rCSI_rCVI_type.m` (plain covariance; closed-form SD1 / SD2).
- **Ledoit–Wolf** — sklearn shrinkage toward a scaled identity, the
  estimator of Sliding's SD1 (LW) / SD2 (LW); for comparison
  only. Relative to the exact covariance it typically raises SD1 by 3–12 %
  and lowers SD2 by 4–10 % on 25–35-pair windows (data-dependent; it can
  lower SD1 in some windows). The robust shrinkage rounds the ellipse
  less (SD1 +4 to +7 %, SD2 −1 to −5 % on ~25-pair synthetic mouse
  windows) and in every window raises SD1 and lowers SD2.

### The ks / kp caveat

**ks = 3 and kp = 12 are the paper's rat (SHR) values** — rest vs
dobutamine, chosen at the inflection point of the paired Wilcoxon Z over
k = 1–20 and checked on WKY rats. **They are not validated in mice.** The
orange note under the controls, the plot title, the recording-level table
and every export (Excel Cover sheet, Prism notes, PDF header) say so.
Calibrate them on your cohort (see *Calibrating ks / kp* below).

### LF / HF (SPWVD)

Tick **LF/HF (SPWVD)** before **Compute** to add a fifth panel with
time-resolved LF and HF power from the smoothed pseudo Wigner–Ville
distribution (a port of `compute_PWVD.m`, Orini et al. 2012 kernel): RR
spline-resampled at 20 Hz, LF / HF summed over the HRV band preset (mouse
default LF 0.15–1.5 Hz, HF 1.5–5 Hz; the paper's rat bands were 0.1–1 /
1–3.5 Hz). The kernel constants ν₀ = 0.03, τ₀ = 0.06, λ = 0.3 are the ones
hard-coded in `compute_PWVD.m` — the toolbox's only set (its file defaults
are Frr = 4 Hz and the human bands); the paper applied them at 20 Hz to
rats. They are defined in normalised units, so their extent in seconds
and Hz depends on the 20 Hz resampling and the 4096 bins; they are not
validated in mice. It runs in overlapping chunks (120 s cores, 60 s
margins; about 40 s per hour of recording; 30 s post / pre ratios within
~0.1–1 % of a single pass). The power is unnormalised (a.u.) — compare it
within a recording, not with the Frequency view's Welch powers. RR gaps
longer than 2 s split the series: each stretch between them is computed as
its own series (the reference code bridges everything), the gaps are
blank, and so are stretches shorter than ~13 s (two periods of the 0.15 Hz
LF floor; 10 s from 0.4 Hz). Shorter gaps are bridged; if they cover
more than 5 % of the time, LF / HF is not computed (the status says why)
and CSI / CPI are still shown.

### Event-locked workflow

<img src="screenshots/15_time_event_locked.png" width="800" alt="Time course tab, Event-locked">

Choose **Event-locked** in the selector of Time course.

1. **Mark the events.** Add one annotation per condition change (injection,
   stimulus…) with the **Annotations** chip of the Signal & Detection bar;
   its **start** time is the event onset. **Suggest from channels…** (in the
   Annotations dialog) lists the events of the file's other channels — the
   keyboard / marker channels (one per key or code) and the trains of
   stimulus pulses of a TTL channel — for you to tick, rename and add
   (Spike2 .smr or its MATLAB export). Above the list, **Keyboard keys**
   shows every key found with how many times it was pressed: untick a key
   pressed by mistake, or one that marks nothing in your protocol, to ignore
   it here and in the **Stim from** list of Compare segments. The choice is
   remembered; no key is ignored until you untick it. A pacing /
   stimulation period is an annotation too (sessions saved with the former
   *Pacing* chip open with their periods as annotations).
   Give events of the same kind the same label.
2. **Compute the Autonomic indices** (Compute in the bar above).
3. **Choose the events and windows.** **Events** = *All*, one label, or
   *(unlabelled)*; **Pre** / **Post** = the windows before and after each
   onset (30 s / 30 s, as in the paper).
4. **Compute event-locked.** The plot shows CSI, CPI, HR (and LF / HF)
   around the onset (vertical line at 0): the bold line is the median
   across this recording's events, the shaded band ± the median absolute
   deviation, the faint lines the individual events. **z-score (display)**
   normalises each series by its whole-recording mean and SD, as in the
   paper's figures; it changes the plot only. The table beside it gives, per
   event, the onset, HR Δ, CSI and CPI pre → post and whether it is valid.
   **Every series and the within-recording test** opens the full list: pre, post
   and delta for HR, D, SD1, SD2, CSI, CPI (and LF / HF), and the Wilcoxon;
   **Copy table** copies one row per event. An
   event is **valid** when **no other annotation starts inside its pre or
   post window or at its onset** (the paper's minimum duration per
   condition; every annotation counts, also those the Events filter leaves
   out), and both windows lie inside the CSI / CPI series and are at least
   80 % covered by computed windows. **Events closer than Pre / Post to
   another event are INVALID** — successive doses would otherwise
   contaminate each other's baseline and response — and so are events too
   close to the start or end of the recording or over withheld stretches;
   the table says why, and invalid events are left out. HR and LF / HF are
   judged on their own coverage.
5. **Read the within-recording Wilcoxon with care.** It compares pre vs
   post over the events of *this* recording only: the events of one animal
   are repeated measures of that animal, so its p-values are descriptive,
   not population inference. **p** is the test's p (exact for small
   samples), **p(z)** the normal p of the z shown (MATLAB `signrank`'s
   approximate p); near 0.05 they can disagree.
6. **Save for calibration.** Fill in **Subject ID** and **Project** in
   the Recording sheet (click the file chip) first: they are stored with
   every event, together with the method, window, ks, kp and pre / post
   windows. **Set the Subject ID for each animal**: the Recording sheet keeps
   its value from one file to the next (a saved session brings its own
   Subject ID back; its Project only fills an empty entry), and the per-subject calibration counts every recording filed
   under one ID as one animal. The status turns orange when the ID looks
   like the untouched default (`subject_01`) or when another recording of
   the project is already saved under it. Saving with the *All* filter
   replaces this recording's previously saved events of the same method
   and window (so a deleted annotation does not linger); saving one label
   only adds or updates that label's events. The status bar confirms how
   many events were written. **CSV…** saves the same rows to a
   file.

Changing the annotations, the peaks or the Autonomic parameters drops the
event-locked result (the panel says why); compute it again.

### Calibrating ks / kp

Once several animals are in the registry, click **Calibrate ks/kp…**:

1. Filter by **Label** (the contrast to calibrate on, e.g. the drug) and
   **Project** (pre-filled with the current project; empty = all), then
   choose the **Configuration** (method · window) — events computed with
   different methods or windows are never mixed. The dialog opens on the
   label with the most events: one condition contrast, as the paper's
   rest vs dobutamine. **All labels** pools different contrasts (vehicle
   and drug, two drugs) into one pre / post pair per animal; the dialog
   says so and Apply asks for confirmation.
2. Keep **Per subject mean** (default): each animal's events are averaged
   first, so an animal with five injections does not weigh five times —
   testing events as independent samples is pseudo-replication. Events
   without a Subject ID are treated as one subject per recording, and
   recordings sharing a default-looking ID are flagged. **Per event**
   reproduces the paper's procedure (it computed Z over trials: 41 SHR
   trials); per subject mean is this app's stricter default. The counts
   line shows n events, n subjects and n recordings.
3. Read the two **Z(k)** curves (k = 1–20): the paired Wilcoxon Z of
   post vs pre for CSI (−ΔD + ks·ΔSD2) and CPI (ΔD + kp·ΔSD1). Because the
   indices are linear in k, these come straight from the stored deltas of
   D, SD1 and SD2 — no recording is reprocessed. The paper's rule is the
   **inflection point** from which Z plateaus; the star marks a knee
   computed as an objective proxy (Kneedle on Z after its last sign
   change). Check that it sits where the curve flattens; dotted grey lines
   mark the rat values, dashed blue lines the current gains, dotted
   horizontal lines |Z| = 1.96 and dash-dot lines the Wilcoxon ceiling.
   Three things to watch, all spelled out under the curves:
   - **The ceiling.** Z is a rank statistic: it moves in discrete steps and
     cannot exceed a ceiling set by the number of units (2.20 for 6,
     2.52 for 8, 3.06 for 12). On that ceiling every animal changes the
     same way and Z cannot rank the gains; no knee is offered when the
     curve moves by fewer than 3 rank steps.
   - **A sign change.** When the heart-rate and HRV terms move in opposite
     directions, Z(k) changes sign: the index shows one direction at small
     k and the opposite at large k (the reversed stretch is shaded). A knee
     on the reversed stretch is marked ⚠ — choose the gain by the
     direction the physiology predicts (a sympathomimetic should raise
     CSI).
   - **In-sample tests.** The tests at gains chosen on these same events
     are optimistic (choosing k among 20 values is a selection the ×2
     Bonferroni does not correct; the paper validated its gains on another
     strain). They are marked *in-sample*: calibrate on one project or
     label, then select another to test at those gains.
4. The table gives, **at the current gains**, the paired Wilcoxon of CSI
   and CPI: n, median ± MAD before and after, z, p, p(z) and p
   Bonferroni-corrected for the two indices. With fewer than 6 subjects
   the exact two-sided p cannot reach 0.05.
5. **Apply ks = …, kp = …** writes the knee values into the Autonomic
   view's ks / kp entries (a gain with no knee is kept); it first asks for
   confirmation when a knee lies on a reversed stretch or labels are
   pooled. **It does not recompute anything**: press **Compute**, then
   **Compute event-locked**, to see the indices with the new gains (until
   then the Autonomic status says the entries differ from the displayed
   result). Report the gains together with the cohort they were calibrated
   on.

**Copy results** puts the test table on the clipboard; **Export cohort
CSV…** writes the filtered registry rows.

### Exports

With an Autonomic result, **Export Excel** adds the **Autonomic** sheet
(beat-wise SD1 / SD2 / CCD windows, recording-level SD01 / SD02 / D0 and
every parameter), **Autonomic_Series** (20 Hz CSI / CPI / HR / D / SD1 /
SD2), **Autonomic_LFHF** and **EventLocked**; **Export Prism** adds CSI /
CPI, D / SD1 / SD2, LF / HF and per-event pre / post tables; the figure and
ZIP exports include the Autonomic and Event-locked plots. The Excel Cover
sheet, the Prism project notes and the PDF report header state the method,
window, ks / kp and the rat-calibration caveat, and the span the indices
cover (first / last R peak and analysis window) — flagged when it is not
the window of the core HRV results in the same file. Since the Autonomic
view needs only the peaks, **Export Excel** also works before Analyze: it
then writes the Autonomic results alone (a Cover sheet saying the core HRV
was not computed, and the Autonomic sheets). The ZIP, Prism, PDF and
figure exports need Analyze.

### References

- Candia-Rivera D. et al. (2025). Modelling the time-resolved modulations
  of cardiac activity in rats: a study on pharmacological autonomic
  stimulation. *J Physiol*. [doi:10.1113/JP288400](https://doi.org/10.1113/JP288400)
- Candia-Rivera D., de Vico Fallani F., Chavez M. (2025). Robust and
  time-resolved estimation of cardiac sympathetic and parasympathetic
  indices. *R Soc Open Sci* 12:240750.
  [doi:10.1098/rsos.240750](https://doi.org/10.1098/rsos.240750)
- Code: [github.com/diegocandiar/robust_hrv](https://github.com/diegocandiar/robust_hrv)
- Schäfer J., Strimmer K. (2005). A shrinkage approach to large-scale
  covariance matrix estimation and implications for functional genomics.
  *Stat Appl Genet Mol Biol* 4:32.
- Orini M. et al. (2012). Characterization of dynamic interactions between
  cardiovascular signals by time-frequency coherence. *IEEE Trans Biomed
  Eng* 59(3):663–673.

---

## Interval delineation

<img src="screenshots/10_morphology_intervals.png" width="800" alt="Morphology &amp; Intervals tab">

Click **Measure intervals** (after Analyze all). The mean beat on the left then
shows where the beats were measured: one line each for P onset, QRS onset and the
J point (median over the beats), with the PR and QRS spans shaded and labelled.
Check that they fall where you expect them; if one is clearly misplaced, open
**Advanced › Search windows…** (see *Wave template* below). **Beats averaged**
(N) and **Permissive bounds** are the only other settings.

Click **Measure intervals** to locate P/Q/R/S/J/T landmarks, the QRS onset
and the QRS offset (J point) on every beat and compute PR/QRS/QT/QTc
intervals with the standard definitions:

- **PR** = P onset → QRS onset;
- **QRS** = QRS onset → QRS offset (J point, end of the S wave);
- **QT** = QRS onset → T end;
- **QTc** = QT corrected with the **preceding** RR (previous R → this R).
  **No correction is applied by default** (formula **None**): the mouse
  QT–RR relation is weak and of inconsistent sign (Roussel et al. 2016, 22
  series: 12 positive slopes, 6 negative, 4 non-significant), so the raw QT
  is what is reported and the QTc column stays empty. Pick Mitchell, Bazett
  or Fridericia to compare with a study that reports a QTc, then read the
  QTc–RR panel: if QTc still rises or falls with RR, the correction has not
  done its job on your recordings.

**Rolling median (beats), N = 32 by default.** On anaesthetised-mouse recordings
the P wave sits at single-beat noise level (P 0.2–0.25 for a noise SD of 0.22 and
an R of 7.3 on the Experiment 13 recordings), so a beat measured on itself mostly
has no PR and a noisy QT. Each row is therefore delineated on the sample-wise
median of N neighbouring beats centred on it and aligned on R; the N control next
to the QTc formula sets it, **0 or 1 measures every beat on itself** (the values of
earlier versions, exactly). N is saved with the session and stated in every report.

- **What it costs.** The rows are smoothed over the window, shown next to the
  control in seconds (N × the median RR). **A shock or stimulus response shorter
  than this window is smoothed**: to read one, lower N, or measure with N = 1 where
  the waves allow it. An episode shorter than about N / 2 beats disappears.
- **Artifacts.** The residual of each beat to the local median beat is read outside
  the QRS (± 10 ms around R). A beat whose residual RMS exceeds 5 × the residual
  level, whose largest residual sample exceeds 15 × the level of those samples (a
  narrow spike, e.g. on the P wave), or whose R sample is more than 40 % away from
  the median beat's, joins no ensemble and its row is left empty: the neighbours say
  nothing about a beat that cannot be read. The level is the local one but never
  above the recording's, so a long noise burst does not raise its own bar (on 248, a
  burst of noise SD 0.7, 10 % of R, is excluded whether it lasts 1 s or 10 s). The
  count is reported. An artifact long enough to reach the neighbouring beats'
  windows condemns them too.
- **T end.** The T wave of the median beat is only a few times its noise, so its
  trailing-edge line can land on either of two candidates from one row to the next
  although the two medians share all but one beat. Each smoothed row therefore takes
  the T peak and T end of the row with the median T end among the N / 2 + 1 rows
  around it (which share at least 3/4 of their beats). On 248 this takes the
  neighbouring rows whose QT differs by more than 5 ms from 26 % to 3 %. A row
  reporting its own beat keeps its own T.
- **Biphasic T.** A low biphasic T (on 248, +0.09 then −0.06) has two candidate ends:
  the end of the first phase (~34 ms after R) and the end of the second (~47 ms).
  Each row used to take the end of whichever phase was the larger on its own median,
  so the choice came and went with the noise in blocks of rows (on 248, 467 rows at
  ~45 ms, 997 at ~34 ms, 284 empty: fake QT steps of ~11 ms that the consensus above,
  over N / 2 + 1 rows, could not remove). Now a biphasic T — a run of the other sign
  right before or after the largest T phase, at least 30 % of it and 4× the noise of
  a median beat — ends where its **last** phase comes back to the PR level, and its T
  peak is its first phase's.
  - *Which phases:* decided on the median of the 8 N beats around each row (a
    decision every N / 2 rows; ~45 s at N = 32), not on the row's own median. The
    Delineation row of the exports states how many rows followed a biphasic,
    monophasic or ambiguous median. A single decision for the whole recording (tried
    first) missed a T that changes during it, deleted QT prolongation episodes as
    NaN, and made a row's T end depend on beats minutes away.
  - *That median's T end:* the line through the times its last phase's trailing edge
    (4 ms moving average) falls through 70, 60 … 30 % of the phase, meeting the PR
    level. The PR level is the mean of every 6 ms stretch of the PR segment weighted
    by its flatness: the one flattest stretch (the QRS-onset baseline) jumped between
    two levels 0.03 apart on the sloping PR segment of 247, moving the T end by
    ~1.7 ms in blocks of rows.
  - *Each row's T end:* that one moved by the lag at which that median's last phase
    fits the row best in least squares — within 4 ms of the lag of the whole T, itself
    searched within ±15 ms; the whole T's lag when the last phase alone is under 3×
    its noise. Fitted on every sample of the T, the lag does not take its slope from
    the noise of a 3–8-sample edge, and keeps every row of a low biphasic T up to
    ~1.7× the noise of 248 (45 % of them at 3.6×).
  - *No T end* on a row whose T is not told from noise or that clearly lacks the last
    phase; where the second phase is 15–30 % of the first, or the medians around
    disagree on how many phases there are (ambiguous — **no row** there rather than
    rows switching); and where that median blends the beats before and after a QT
    change (its edge crossings are not on one line: those rows are measured on their
    own median, often without T end for a few seconds).
  - *Limits:* a T end that shifts is read in full, a T that widens at ~3/4 of its
    change. A QT change shorter than that median (~45 s) is read with up to ~3 ms
    error. A notched T (two humps of the same sign) ends at its first hump, as
    before.

  On 248 QT is now 49.9 ms [49.5–50.4] on 99.8 % of the rows (39.0 [38.1–48.9] on
  83.8 % before), on 247 50.0 ms [49.6–50.3] on 99.7 % (39.2 [38.6–40.3] on 99.1 %):
  ~11 ms longer (QTc ~8 ms), the negative phase now counting as part of the T. Rows
  measured on their own beat, and N = 0 or 1, keep the end of the largest phase (on
  247 the median T end is 33.6 ms at N = 1, 43.8 ms at N = 32): compare recordings at
  the same N. On synthetics of known truth with those shapes the T end is 0.3–0.7 ms
  late at the noise of 248.
- **Premature beats.** A beat whose preceding RR is under 70 % of the local median
  RR, the beat after it, and a beat ending an interval over 130 % of it join no
  ensemble and report **their own single-beat delineation**, never their
  neighbours' morphology (so they may have no PR). Their rows have `ensemble_n` = 1.
  A row left with fewer than N / 4 usable neighbours also reports itself. When no
  row has them (N far above the beats measured), every row is its own beat and the
  frame is labelled and reported per beat.
- **QTc.** A median QT comes from all the beats of its ensemble, each after its own
  preceding RR, so it is corrected with the **mean preceding RR of those beats**
  (`RR_ensemble_ms`); `RR_ms` stays the row's own. Pairing it with the row's single
  RR would turn that RR's beat-to-beat fluctuation into a false variation of QTc
  against RR. Beats alone keep the plain definition above. On the two Experiment 13
  recordings the choice moves the median QTc by less than 0.1 ms.
- **What changes in meaning.** The IQR and the distribution plots show the spread of
  smoothed values, narrower than the single-beat spread. **Beat-to-beat QT
  variability is not reported** (measure with N = 1 for it). The QTc–RR panel is
  plotted against the ensemble RR, and its points are not independent beats. The
  **AV-delay check** of Events reads this PR, and only a run of at least N rows
  counts: neighbouring rows share most of their beats, so one delineation error
  would otherwise read as sustained (on the Footshocks recording, three false runs of
  10–16 rows at PR ~60 ms where the single beats read 48).
- **Old sessions** restore unchanged and labelled per beat; the N in the control
  stays as it was (N applies to every recording of the run), so with N above 1 their
  intervals show as out of date until you measure again. Changing N has the same
  effect on any measure, as soon as it is typed.

The `ensemble_n` column gives the beats behind each row (1 = its own beat, 0 = left
empty as an artifact). The landmark columns of a smoothed row are read on its median
beat, placed relative to its own R.

QRS onset is the first departure from the PR-segment baseline (Q-wave onset,
or the R upstroke when there is no Q); the J point is where the S wave returns
to that baseline. The mouse J wave that follows is early repolarisation
(Boukens et al. 2014), so it belongs to QT, not QRS. The PR baseline is the
last flat stretch the detector finds on each beat before the Q/R, so a widened
QRS (e.g. after a drug) is measured in full. QRS onset, J point and T end are
each placed where a least-squares line through the middle (30–70 %) of the
wave edge meets that baseline (a Q or S wave counts as the initial / terminal
QRS deflection once it dips more than 2 % of R, or 3× the PR-segment noise,
below the baseline; the R wave uses 5 %). With a rolling median (N > 1), a small
**initial QRS wave** of the other sign that the Q (or R) runs straight out of —
peaking at most 3 ms before the Q is back near the baseline, and more than 1 %
of R and 5× the noise above both the PR baseline and the level it rises from
(the trace 5–8 ms before its peak), on a 1.5 ms moving average — starts the QRS,
and QRS onset is where the line through the times that wave rises through 30, 50
and 70 % of its height meets that level, not the Q edge. Whether there is such
a wave, and how far its onset leads the Q edge, is decided on the median of the
max(8 N, 256) beats around each row (the majority of the neighbouring such
medians), not on the row's own median, and each row's QRS onset is its own
Q / R edge onset moved by that lead. On the Experiment 13 recordings (248: +18 %
of R at −6 ms before a Q at −2.5; 247: +2–3 % at −7.5 before a Q at −4.5) the Q
edge started the QRS 3–4 ms late: QRS onset is now −8.3 ms (248) and −9.2 ms
(247), QRS 11.2 → 15.3 and 12.2 → 15.3 ms, PR 3–4 ms shorter and QT 3–4 ms
longer (only those intervals and QRS onset change; the same at N = 8). A wave
still rising at the start of that 3 ms span is the end of a P running into the
QRS, not counted, and neither is a PR segment that merely sits above a PR window
landed in the negative phase of a biphasic P. A row measured on its own beat,
and N = 1, keeps the Q / R edge (the 247 wave is under 5× a single beat's
noise): QRS is ~3–4 ms shorter and PR as much longer there, so switching N moves
PR that much relative to the 55 ms AV-delay cutoff. A wave within about a third
of the threshold (on a synthetic, 1.4 % of R at 2–3× the 248 noise) can still
count on some stretches of 16 or more rows and not on others (QRS onset ~3.5 ms
apart). P onset is placed the same way on
the P-wave upstroke, searched up to 30 ms before the P peak (when a P riding
on the previous T never returns to the baseline, the part of the upstroke
above the T–P junction is used, and the onset is not placed before that
junction). With a rolling median (N > 1), a **biphasic P** — a trough the other
way first, at least 25 % of the peak and above the P detection threshold — starts where the trace comes back up
through the PR baseline after that trough, provided the P peak follows within
8 ms (a trough farther away is the previous T's tail; a T tail ending less
than ~4 ms before a fast-rising P can still move the onset that much earlier):
on a notched P the upstroke line breaks on the shoulder, or lands on the
notch about 4 ms late, depending on how high the shoulder rises.
The foot of the trough would be the earlier atrial onset, but at N = 32 it is
not reliable (its SD within 30 s is 5–13× the up-crossing's on the Experiment 13
recordings), so PR starts at the up-crossing; on the Footshocks recording this
took PR from 69 % of the rows at 46.2 ms (with a false step from 45 to 48 ms
around 600 s) to 99.7 % at 48.8 ms. A row measured on its own beat (premature
beat, too few ensemble members) keeps the upstroke line. The rule depends on
polarity: in the mirror image of a biphasic P (a smaller first phase of the
peak's own sign, then a larger phase the other way) the P peak is that first
phase and the onset stays at the foot of the deflection, so its PR reads about
4.5 ms longer than the same shape the other way up; neither Experiment 13
recording has that shape. The P peak is searched after the previous beat's T peak and
measured against the PR baseline, so at 500–700 bpm the previous T wave is
not taken for this beat's P (PR read ~60 ms instead of 42 at 500 bpm before,
with false "Sustained PR prolongation" events); a beat without a P wave
above 3× the noise gets no PR. The mouse T-wave end is gradual: check where
**T offset** lands on the mean beat. Each beat is delineated in its own
window — up to ±100 ms, at most 70 % of its preceding RR before R and of its
following RR after R (a neighbour closer than Min RR is ignored) — so a
premature beat only affects itself and its neighbours; the exports and the
text report give the number of beats whose window was shortened (row
**Beat window**). QTc uses the preceding RR only when it is inside the Min /
Max RR bounds set for HRV. Both QRS landmarks appear in
**Search windows…** (Morphology & Intervals tab, Advanced) as "QRS onset" and "J point" for display;
neither they nor the P onset and T end are clamped to the template windows. A landmark
that cannot be placed inside the beat window is left empty (the beat gets no
PR/QRS/QT) rather than being set to a window edge, and a template
auto-updated by one recording no longer shortens the next recording's QRS or
QT. This version also fixed: a beat window sized from the recording's
shortest RR (one premature beat removed QT from every beat and cut PR; at
~500 bpm the T end fell outside it), a P onset capped ~9 ms before the P peak
by the default template (PR 3–6 ms short with a 12–15 ms P upstroke; long PRs
were truncated to plausible values and are now measured, or rejected beyond
80 ms), Q waves of 2–5 % of R being skipped (QRS onset ~3 ms late), and QTc
empty for RRs above 333 ms even with a widened Max RR. It removed a
noise-dependent shortening of QT (several ms at
2–4 kHz) and of QRS, and QRS onsets before −22 ms or T ends before 60 ms after
R are no longer reported at those default-window limits. Earlier versions
measured PR to the Q nadir, QRS between the Q and S nadirs and QT from the R
peak (QRS and QT were shorter than in the literature) and corrected QT with
the following RR; a session saved by those versions is shown as **legacy** in
this tab and in the exports until you click **Measure intervals** again (its
QTc is re-paired with the preceding RR, or left empty — and stated so — when
the saved table has no R-peak times). The
line under the plots states which definitions the numbers use.

**Wave template (per recording).** The search windows that guide the
landmark detection belong to the recording. A newly opened recording starts
from the saved default template, or the built-in mouse defaults when none
was saved. Change it in **Advanced › Search windows…** (Morphology & Intervals
tab): drag a line or a window edge, or **Fit to this beat** (calibrated on the
mean beat), then **Apply to this recording**: this writes nothing to disk, the
template is saved with the recording's session, and the intervals already
measured are measured again with it. **Save as default for new recordings** is
the only action that changes the default for recordings opened later
(recordings already analysed keep their own template). Delineation
itself never changes or saves a template, so a recording gives the same
intervals whatever was analysed before it. Another channel of the same file
counts as another recording (often another animal): Detect Peaks on a
different channel drops the template made on the previous channel (the status
line says so) and the new channel starts from the saved default. The
template's provenance (built-in
defaults / saved default template / loaded from *file* / auto-calibrated,
refined or edited on this recording) is shown in the title of the Search
windows dialog, in the Intervals status line, and as the "Wave template" row of the text report,
the Excel Cover sheet and the Prism notes, with the window centres. Earlier
versions narrowed the template to each recording after every run and re-saved
it as the default; a default written that way ("auto-updated") is ignored in
favour of the built-in defaults, and intervals computed by those versions show
"Wave template: not recorded".

Under the QT violin, with N = 1, **beat-to-beat IQR · range** is the spread of QT
across the beats of this single lead. It is **not** classical QT dispersion (an
inter-lead measure of one beat) — earlier versions called it "dispersion";
report the IQR, as the range is dominated by delineation outliers. The
text report, the Excel Cover sheet and the Prism notes carry the same
"Interval definitions" and "QT variability" rows, and the PDF report a QT IQR
row and a definitions footer. The panel on the left is a beat
verifier — step through individual beats (or the ensemble average) and
correct the template if the automatic landmark placement looks wrong
before trusting the QT/QTc numbers. The **QTc formula** dropdown switches
between (RR in ms):

- **Mitchell** (default, mouse-calibrated) — QTc = QT / √(RR / 100), Bazett
  normalised to a 100 ms mouse RR;
- **Bazett** (human) — QTc = QT / √(RR / 1000);
- **Fridericia** (human) — QTc = QT / ∛(RR / 1000).

Bazett and Fridericia are calibrated for a 1 s human RR and inflate QTc
~2–3.5× at mouse heart rates — use them only to compare with studies that
report them. The distribution plots on the right update immediately; check
the **QTc–RR** panel (a well-corrected QTc shows no slope against RR) rather
than trusting one formula's number blindly. Because the QT–RR relation is
weak in mice, always report the **uncorrected QT** alongside QTc. The formula
in use is recorded in the Excel, Prism and PDF exports, and saved with the
session.

---

## Abnormal events

<img src="screenshots/11_events.png" width="800" alt="Events tab showing the event ribbon and episode cards">

Click **Classify events** to detect bradycardia/tachycardia runs, pauses,
premature beats (isolated, couplets and runs — RR-based, see below),
irregular-rhythm runs, and AV conduction-delay
episodes — all measured against this recording's own baseline heart
rate, not a fixed cutoff. The color-coded ribbon at the top gives an
at-a-glance view of where events cluster; each card on the left is one
episode. Click a card (or a ribbon segment) to zoom the RR-series plot
straight to that episode — in the screenshot above, the one event of the
recording, the isolated premature beat at 247.7 s, is listed with its exact
timing and severity.

The baseline is always the first N seconds of the analysis window. The mockup's
second choice, "30 s before an annotation", is **not available**: it would be a new
calculation, left out of this redesign, which changes no number.

**Baseline**, **ΔHR threshold (%)**, and **Min run (beats)** at
the top control sensitivity — widen the baseline window or loosen the
threshold if real events are being missed, or tighten them if normal
variability is being over-flagged.

### Premature beats (RR-based)

A beat is **premature** when the RR interval it ends is shorter than 70 %
of the reference RR: the median of the 10 intervals before the group of
premature beats or, if smaller, of the 10 from the interval the rhythm
returns on — so a run must be shorter than the rhythm on both sides of
it. The group must end (rhythm back above that bound) within **30
beats**: a longer stretch of short intervals is a rate change, left to
the tachycardia rule, and a group still under way at the end of the
analysed window is not counted. Earlier versions compared each interval
with the median of its 10 neighbours, which a run of 6 or more beats
pulled down itself: such runs were never reported (they appeared as
irregular runs or tachycardia). They are now counted. A stretch of
normal (1:1) conduction between two 2:1-blocked stretches has the same
timing as a run and is reported as one — look at the bradycardia events
around it. This uses R-R
timing only: it **cannot distinguish ventricular from supraventricular**
premature beats — check the morphology on the ECG strip (click the card)
before calling one ventricular. Earlier versions labelled these "ESV"
(ventricular extrasystoles) and only reported runs of three or more.

Consecutive premature beats are grouped and each group is one event:
**isolated premature beat** (1, INFO), **premature couplet** (2,
WARNING) and **premature run ≥3** (ALERT). The header of the event list
and the action-bar status give the counts and **per-hour rates** — per
hour of the analysed span (first to last analysed beat), so a rate from a
short window is an extrapolation; the span is shown next to it. The same
counts, rates, span and definition go to "Copy table", the Excel
export (`Premature_Beats` and `Abnormal_Events` sheets, Cover rows), the
PDF report's abnormal-events panel, the first page of the abnormal-event
strips PDF, and the Prism project notes.

**Artifact correction does not hide them.** Automatic (or reviewed)
artifact correction removes ectopic beats from the peaks used for HRV.
The classification puts every peak removed as *ectopic* back before
looking for premature beats; such events say "N removed by artifact
correction" and the summary gives how many were removed. A very premature
beat (coupling interval below Min R-R, ≈ 67 ms) is removed as *duplicate*
or *non-physiological* instead: it is put back too when the interval its
removal leaves is long (> 1.2 × the median of the 10 intervals around
it) or is followed by a compensatory pause, and its closest gap is
≥ 0.35 × that median. A duplicate / non-physiological removal that leaves
a normal interval is a spurious double detection: it is **not** counted,
and the summary row "Removed as spurious detections" says how many. Peaks
removed in sessions saved before the removal types were recorded have no
type: they are judged by the same interval test only, and the summary
("Removed peaks of unknown type") and status bar ask you to re-run
artifact correction for the full check.

**Exports follow the current peaks.** The classification records the
peaks and removed beats it ran on. If the peaks are edited or
re-detected, the artifact correction changes, or the analysis window
moves afterwards, the Excel / PDF / Prism exports leave the abnormal-event
results out and say so (Cover row, PDF panel, status bar), and the
abnormal-event strips PDF asks you to re-run the classification. The
`Premature_Beats` sheet gives the analysed window's start and end with
the span. The long interval left spanning a
removed beat is not reported as a pause, and an irregular-RR run that
overlaps a premature beat is not reported on top of it (both used to
inflate the event list). If the list grows past 400 events, only the
first 400 get a card; the counts, ribbon and exports still cover all of
them.

---

## Report tab

<img src="screenshots/12_report.png" width="800" alt="Report tab">

What goes out, in one place. **Export…** in the header leads here. This screen, the
text report, the PDF's key metrics and the **Metrics** tables of Excel and Prism read
one table of value, unit, basis n and state (the PDF gives the module states in its
header, the text report on the title of each block; in Prism a cell holds a number, so
unit and state are in the row title). The other Excel sheets and Prism tables hold
the series those values come from, without basis n or state.

- **Provenance**: file, subject, analysis window and beats, filters, RR bounds,
  excluded RR, artifact correction, HRV bands, QTc formula, Autonomic method.
- **What is in this report**: one line per module (Signal quality, Rhythm & HRV,
  Time course, Autonomic CSI/CPI, Intervals, Events) with its state, its key
  result and an **Include** tick (greyed for a line not computed: nothing to
  include). A line out of date says why next to its value. A last line,
  **Breathing (experimental)**, shows the Breathing tab's state and result with
  its own Include tick: on by default when the breaths were found on the current
  peaks, off when on earlier ones.
- **Export Excel**, **GraphPad Prism**, **PDF report**, **Copy text** and
  **Save .txt**. **More ▾** holds the other exports: RR intervals CSV, Figures
  (each in PNG 300 dpi, PDF and SVG, on white whatever the theme, 17.5 cm wide
  with journal font sizes; the PDF / SVG text stays editable in Illustrator or
  Inkscape), Everything (ZIP: Excel + figures) and Events PDF.

**Include** decides what the Excel workbook, the ZIP (its workbook and its
figures), the Prism file, the PDF report and the text report hold. It is on by default for what is
up to date, off for what is out of date, and a line not computed has nothing to
send. A tick holds until the line's state changes, and is saved with the session;
opening another recording starts again from the defaults (or from that recording's
saved session).
Whatever a computed module left out is named: on the Excel Cover, in the Prism
notes, in the PDF footer, in the text report and in the status bar. With every
module included, the exports hold everything computed. The RR CSV, the figure exports and
the Events PDF are exports of one thing you asked for: Include does not touch them.

What a line left out takes with it:

| Line | Excel | ZIP figures | Prism | PDF | Text |
|------|-------|-------------|-------|-----|------|
| Signal quality | Cover row, `quality.*` Metrics rows | — | — | — | — |
| Rhythm & HRV | `HR_Statistics`, `RR_Timeseries`, `HRV_*`, Cover rows | `01_rr_hr`, `02_rr_hist`, `03_psd`, `05_poincare` | RR and HRV tables | Metric rows, Poincaré | Heart rate, HRV and RR asymmetry blocks |
| Time course | `Epochs` | — | Sliding and Epoch tables | — | — |
| Autonomic CSI/CPI | `Autonomic*`, `EventLocked`, Cover rows | `08_autonomic_csi_cpi`, `09_event_locked` | Autonomic and event tables, notes | Header line | — |
| Intervals | `ECG_Intervals`, Cover rows | `06_intervals`, `07_beat` | Interval tables, notes | Metric rows, footer | Intervals block, definitions |
| Events | `Premature_Beats`, `Abnormal_Events`, Cover rows | — | Notes | Events panel | — |
| Breathing (experimental) | `Breathing (experimental)`, Cover row, `breathing.*` Metrics rows | `10_breathing_experimental` | Metrics table rows | — | Breathing block |

**Breathing in the exports (experimental).** The `Breathing (experimental)`
sheet opens with a warning (the breaths are found from the trace, not
measured: check them in the Breathing tab), then the settings they were
found with (band, QRS blanking, k, average beat subtracted, auto-tuned or
typed, R peaks, noise stretches, your edits), the summary (rate, intervals,
bursts, breaths in noise, the heart rate with the breathing) with units, and
one row per breath — the Breathing tab's CSV columns (times from the
recording start, each doubt, in the analysis or not). Each Metrics row says
*experimental* in its Note. The ZIP figure is the Breathing tab's view as it
is on screen.

The Excel **Metrics** sheet lists one row per value: value, unit, basis n, state.

**▸ Text report** opens the plain-text version for a lab notebook or a quick
message to a colleague, without needing the full PDF/Excel export. It opens with
a **PROVENANCE** block — the rows needed to
reproduce the numbers, identical to those of the Excel Cover sheet, the
Prism project notes and the PDF footer:

- **Signal crop**: the load-time crop (Start / End crop) in file time, or
  "none (whole file)". Every time in the reports — analysis window, R
  peaks, events — is relative to the crop start. (Absent for sessions
  saved before it was recorded.)
- **Analysis window** (or "full recording") and **Analysed duration**:
  window end − start, plus the first → last analysed R-peak span. The
  duration tile shows this analysed duration. (Earlier
  versions showed the absolute time of the last beat, which also counted
  the time before a windowed analysis start.) A window end entered past
  the end of the signal is clamped to the signal end, and the row says
  which end was entered.
- **Filters** applied when the peaks were detected (band-pass cut-offs,
  notch, NeuroKit2 clean method, or raw signal). The cut-offs are the ones
  the band-pass really applies at the recording's fs: each is clipped to
  [0.01, 0.99] × Nyquist, so at 2 kHz a 1 Hz low cut-off is in fact 10 Hz,
  and the row then shows both the effective and the entered band.
- **RR intervals / RR excluded / RR bounds (HRV)**.
- **Artifact correction**: beats removed by type, or "not applied". The
  counts cover the whole recording: correction runs before the analysis
  window is applied. Results from older versions, which bridged the RR
  intervals around a removed beat, say so and ask for a re-run.
- **QTc formula**: the formula actually used (Mitchell, Bazett or
  Fridericia), with the preceding RR.
- **Interval definitions**, **Delineation** (per beat or rolling median: N, window
  in seconds, exclusions, QTc pairing, limits), beat-to-beat **QT variability**
  (not reported under a rolling median) and the
  **Wave template** used.

The **RR-asymmetry** block uses the successive valid ΔRR (never across an
excluded interval) and the published conventions, the same as NeuroKit's
HRV_PI / HRV_GI on the Excel HRV_NonLinear sheet:

- **Porta index (PI)** (Porta et al. 2008) = number of Poincaré points
  below the identity line (accelerations, ΔRR < 0) / number of points off
  the line (ΔRR ≠ 0) × 100. Points on the line (ΔRR = 0, listed as
  "No change") are not in the denominator.
- **Guzik index (GI)** (Guzik et al. 2006) = Σ distance to the identity
  line of the points above it (decelerations, ΔRR > 0) / Σ distance of all
  off-line points × 100 (distance = |ΔRR| / √2).

Both are 50 % for a symmetric series and NaN when no ΔRR differs from 0.
Earlier versions showed the acceleration share of Σ ΔRR² as "Guzik" and
counted ΔRR = 0 in the Porta denominator, so values from those versions
differ. The Excel Cover sheet ("HR asymmetry") states the same convention.

References: Guzik P. et al. (2006) Heart rate asymmetry by Poincaré plots
of RR intervals. *Biomed Tech* 51:272–275. Porta A. et al. (2008) Temporal
asymmetries of short-term heart period variability are linked to
autonomic regulation. *Am J Physiol Regul Integr Comp Physiol*
295:R550–R557.

The "Poor-shape-match time" of the full export tables and the RR CSV "quality"
column both attribute each RR interval to the scored beat it starts at
(in the CSV: the row's Time_s − RR_ms, Time_s being the interval end).
For a session saved by an older version, which did not record the scored
beats, they are rebuilt on restore from the restored peaks; when that is
ambiguous that value and the CSV column are left out
and the status bar says to re-run Analyze.

The RR-asymmetry bar chart (Rhythm & HRV) shows decelerations and accelerations as
shares of the pairs with ΔRR ≠ 0, so the acceleration bar equals the
Porta PI and the dashed 50 % line marks symmetry; the ΔRR = 0 pairs are
given as a separate "No change" count under the bars. In the Prism
Non-linear table the rows are "Porta Index PI (%)" (formerly "Porta
Index") and "Guzik Index GI (%)".

A saved session keeps the analysis window the results were computed on
(window entries applied later without re-running Analyze are restored as
entries only) and the filters / crop the signal was prepared with; the
restore re-prepares the signal from those, so the restored results and
their provenance rows match.

Every value carries its unit. VLF / LF / HF are absolute powers in **ms²**;
"n.u." only labels LFn / HFn (LF or HF / (LF + HF)). A missing value is a
bare "—", without a unit. The report and the PDF
page are in English. In the Excel export the Cover row **Recording
duration** is the signal length; the HR_Statistics sheet has
`Recording_duration_s`, `Window_start_s`, `Window_end_s` and
`Analysed_duration_s` (it used to have a single `Duration_s`, the signal
length).

---

## Parameters & interpretation

<img src="screenshots/13_parameters_dialog.png" width="420" alt="Parameters dialog, top section">

Open **Parameters** (**⋯** menu of the header, right side) for the app's
preferences, kept between sessions:
artifact auto-correction and what **Analyze all** includes. The settings of
the recording open each have one place: channel, subject, experiment,
sampling rate and crop in the **Recording sheet** (click the file name in the
header); filters, polarity and the SG options in **Filters**, and method,
threshold and RR bounds in the bar of Signal & Detection. Metrics use mouse-calibrated
algorithms, but protocol-specific reference ranges are not currently
selectable in the application. Interpret results using validated reference
data for your strain and experimental conditions.

---

## Exporting & saving your work

- **Save Session** (header, or `Ctrl+S`) keeps your **work**: it writes a
  `.ecgsession` file with every result computed so far, so reopening it
  later restores the exact state — no need to re-run detection or analysis.
  It writes no result file: the **results** (HR, HRV, a comparison...) are
  saved from each tab (Report tab exports, Compare segments' Excel… /
  Prism…, Group tab...), each in the file and the place you choose.
- **Nothing lost by mistake.** Opening another recording (Open, the recent
  files, **Choose…** for another channel) or closing the window first asks
  **Save the session?** when the recording open has work its saved session
  does not hold: peaks added or removed, noisy regions, annotations, breaths
  corrected, a comparison run in Compare segments, results computed. *Yes*
  saves, then goes on once the session is written; *No* goes on without
  saving; *Cancel* stays. Opening a file and detecting its peaks alone is not
  asked about, nor is looking at a tab. To save without being asked, turn on
  ⋯ › **Parameters…** › *Analyze all includes* › **Save the session when
  Analyze all ends** (off by default): the session is written once the chain
  has run to its end on the recording.
- The **Report** tab holds the exports with their Include ticks and the
  provenance, and every export: **Excel…**,
  **Prism…** (`.pzfx`), **PDF…** (signal strip, key metrics,
  Poincaré diagram, abnormal-events summary), **.txt…** / **Copy text**,
  and under **More ▾** the RR intervals CSV, the figures, the ZIP and the
  per-episode annotated Events PDF. The header's **Export…** opens a menu of
  the same Excel, Prism and PDF exports, and the Report tab. Every tab names
  its exports the same way: **Excel…**, **Prism…**, **CSV…** for a file,
  **Copy table** for the clipboard (it pastes into Excel cell by cell). Time course > Autonomic
  results add their own Excel sheets and Prism tables (see
  [Exports](#exports) in the Autonomic section).
- **Save for calibration** (Time course > Event-locked) keeps
  each recording's per-event autonomic results in the local registry, for
  the cohort calibration of ks / kp.
- If you're building a training set for the ML R-peak detector, **Add
  recording to training examples** (Signal quality panel, ML DETECTOR
  section) caches this recording's corrected peaks without needing a full
  session save (see [ML R-peak detector](#ml-r-peak-detector)).
- A saved session also restores the Recording sheet (channel, rate, crop,
  Subject ID), the detection bar (method, threshold, Min / Max RR), the
  Filters popover (including SG options and the raw / filtered view), the
  auto-correction switch and the analysis window.


### Experiments: which recordings make up which experiment

When a recording is opened (and its session does not name one), the app asks
**which experiment it is part of**: one of the experiments of this computer
(the app keeps their names and dates and offers them again at every file;
the last used is ticked), a **new experiment** (a name and a date), or **No
experiment (isolated recording)**. The header shows it beside the app's name
("No experiment" for an isolated one); click it to change. The experiment is
the recording's *Project* (Recording sheet), which the session keeps:
reopening a saved recording brings its experiment back without asking.

Each experiment of the list has **Rename** (its name and date; its saved
recordings follow, their sessions included, so the Group tab still finds
them) and **Delete** (out of the list only: its recordings keep their
session and their experiment's name; create an experiment of that name again
to find them).

**The group comparison of an experiment**: once each recording is analysed
and its session saved, Group tab → **From an experiment…** builds the group
table from every mouse of the experiment (whole signal, time course,
annotations, events, and the segments), without reopening the files. A
mouse recorded twice (two files) is two recordings; whether they are paired
is decided in the Group tab (*By: Condition*).

The app writes no file of its own: you save each result from its tab, where
you choose.

---

## Breathing tab

The **Breathing** tab (still being developed) finds the breaths in the ECG
trace. It is kept apart from the other analyses: only Compare segments and
the group table use the breaths (below), and the session keeps the settings,
your decisions and your edits (the breaths are found again from them).
Opening the tab
after **Detect Peaks** finds them, with the settings auto-tuned for the
recording; ● on the tab head says they were found on the current peaks, ◆ on
earlier ones (**Find breaths** again).

The tab shows, on one line, the settings (band, blanking, k, **Subtract
beat**), **Auto-tune**,
**Find breaths**, **CSV…** and **?** (how the breaths are found, the
settings chosen, the rules below); then the summary tiles (breaths, median
rate, interval CV and RMSSD, burst duration, **HR swing / breath**, doubts)
and one view at a time:
- **Trace**: the ECG with each breath's burst shaded, over the activity
  envelope (grey: the EMG activity, the beats taken out; blue: smoothed) with
  one dot at the top of each burst. 10 s at first: the **2 s · 5 s · 10 s ·
  30 s · 1 min** buttons beside the arrows set the window, and the mouse wheel
  zooms in and out around the time under the cursor (1 s to 2 min). ◀ ▶ move
  one window, ◀◀ ▶▶ six; the toolbar still zooms on a box;
- **Rate over time**: the breathing rate (a line: the median of 9 breaths,
  over the faint rate of each breath, 60 / its interval) with the heart rate
  (5 s running median) and the median rate of the whole recording (dashed;
  **Median** shows or hides it). **All / 30 min / 10 min / 2 min** set the
  span shown (◀ ▶ move half of it), the mouse wheel zooms in and out around
  the cursor, and the rate axis fits what is shown; click a time to see the
  trace there;
- **Distributions**: the breath intervals and the burst amplitudes (log
  scale), each with the threshold that flags an event;
- **HR per breath**: every breath cycle stretched to the same length and the
  heart rate averaged over them (mean ± standard error per twelfth of the
  cycle, 0 % at the breath's burst), with the coupling score and the point of
  the cycle where the heart rate peaks;
- **Swing vs rate**: one point per breath cycle, the heart rate's swing in
  that cycle against that cycle's own breathing rate, with the straight line
  through the points, its slope and their correlation. The swing follows the
  breathing rate on its own — slower breathing leaves the vagus longer to
  act, so the swing grows without the vagal drive changing — so two
  conditions that breathe at different rates cannot be compared on the swing
  alone. A clear slope means the breathing rate has to be taken into account;
  a flat cloud means it can be set aside;
- **Around events**: the breathing rate and the heart rate around each
  event, an annotation's start (a stimulation, an injection; **Events**
  chooses the label, *All* takes every annotation). **Before (s)** and
  **After (s)** set the windows (30 s and 60 s by default). One faint line per
  event, the median ± MAD over the events in bold, the event's median
  duration shaded; each graph's title gives the median before → after, the
  median change and the paired two-sided Wilcoxon test (an event counts for a
  rate when 80 % of both windows have it; the excluded intervals are left
  out). **Events CSV…** writes one line per event (before, after,
  change, whether it counts).

**The heart with the breathing.** The **HR swing / breath** tile is the
respiratory sinus arrhythmia: in each breath cycle (one breath to the next,
at least 3 beats) the beat-to-beat heart rate's maximum minus its minimum,
the median over the cycles. Its note gives the lag at which the heart rate
follows the breathing rate (their cross-correlation over the slow changes,
10 s averages, within ±30 s; negative: the heart rate leads) and their
correlation there.

**Annotate: Breath and Noise.** A weak breath can be missed, a noisy
stretch can give false ones. **Annotate** (under the views: **Off · Breath ·
Noise**) works on the Trace:
- **Breath**: a click where a breath was missed adds one (placed on the top
  of the activity nearby, circled in green), a click on a breath's dot removes
  it (a grey ×). Before you click, the mouse shows what the click would do:
  the breath it would add (a green circle, its burst shaded on the ECG), the
  one it would remove (a ×), or that a breath is already there.
- **Noise**: drag over a stretch too noisy to trust; it is shaded grey and
  hatched, on the Trace and the Rate. Its breaths leave every statistic, and
  the intervals touching it leave the interval statistics (not bridged). A
  click on a noise stretch removes it. A moment after you mark or remove one,
  the breaths are found again (same settings) with the noise left out: none
  is looked for there, and the breathing rhythm and the thresholds come from
  the rest of the trace. A movement of a second or two (activity far above
  its usual level for longer than a breath: its running median over 0.5 s
  above 4× the usual one for at least 0.3 s) is **left out automatically**,
  0.2 s wider on each side: left in, it made the rhythm read several times
  too slow and most breaths go missing. The status line says how many
  stretches were left out (and the notes of the export when they were);
  mark them as noise to see them and to keep them out of the other results.

**Undo** takes back the last annotation. The annotations are kept by time:
they apply again when the breaths are found with other settings (**Find
breaths**, **Auto-tune**), and every count, Compare segments, the Group table
and the CSV (columns *added_by_user*, *breath_in_analysis*,
*interval_in_analysis*) use them; *Breaths in noise (n)* says how many breaths
the noise left out.

**How much correcting it needed.** Once you added or removed breaths, the bar
under the views says, outside the noise, the share of your breaths (as you
left them) the detection had found, and the share of its own breaths you
kept — on this recording, its sensitivity and its precision against you.

The annotations (shaded, with their label) are drawn on the Trace and the
Rate; the Spike2 marker channels and the noisy regions are not, so the
breaths stay readable.

**Doubts: shown, not decided.** The breathing is irregular at places, and two
rules point out what may need a look: a **long interval** (at least 2× the
median of the ~9 intervals around it: a missed burst, a gap; compared with its
neighbours, so a breathing that slows down is not flagged all along) and a
**large burst** (at least 2.5× the median amplitude: a deep breath, or noise
from a movement or the cable). They are doubts, nothing more: every breath
stays in the analysis. The **Doubts** bar under the views shows them one at a
time (◀ ▶ or the arrow keys, or click the *Doubts* tile), in the middle of the
trace; what you see there you settle by annotating — a breath added or
removed, a noise stretch over it (a doubt in noise is greyed, *in noise*, and
no longer counted). When a long interval has a weak bump of activity in its
middle (at least a tenth of the usual breath's prominence), it is circled in
orange as a **possible breath ?** and **Add the possible breath** (or **A**)
adds it as a Breath annotation: the interval, split in two, is no longer a
doubt. **Save Session** keeps the settings the breaths were found with and
your annotations; on restore, the breaths are found again with those settings
when the tab opens and the annotations apply as before. Sessions saved by
earlier versions, with events kept or excluded, still open: each excluded
event becomes a noise stretch over it (the same breaths and intervals left
out), the kept ones are dropped.

On subcutaneous leads each breath shows as a short burst of fast, small
activity between the beats (the respiratory muscles). The tab band-passes
the trace (the EMG band), takes off the average beat (**Subtract beat**: for
each beat, the median of the 31 beats around it, aligned on it to the
sample and scaled to it; only ±3–5 ms around the R peak are then blanked) —
or, unticked, blanks every QRS / T around the R peak (−15 to +35 ms by
default, half of each cycle at 600 bpm) —, takes the RMS of the rest on 10 ms
bins (less what every beat leaves there, its
beat-locked median), finds the breathing rhythm (0.2–6 Hz, i.e. 12–360 / min,
from all its harmonics, so slow breathing is not mistaken for twice its rate)
and keeps one burst per cycle. The smallest spacing allowed between two
breaths follows the rhythm of each minute of the recording, so a breathing
that speeds up a lot over a long recording still gets one breath per burst.
Where it speeds up for a few seconds only (a stimulation, an arousal: twice
the rhythm of the minute around it), a peak that falls in the middle of two
breaths and is at least half as prominent as them is kept as a breath too.

**Settings chosen per recording.** The tab finds them **auto-tuned**: on up
to four 60 s windows spread over the recording it picks
- the **blanking around each beat**, from the average fast activity locked
  on the R peaks (where it stands above 3× its level between the beats);
- the **band**, among 50 / 100 / 150 / 250 Hz × 400 / 600 / 900 / 1500 Hz
  (below 0.45 × the sampling rate), whose activity has the clearest breathing
  rhythm (*rhythm clarity*: the share of its power at the breathing rhythm),
  among the bands that agree (within 15 %) on the rhythm most of them find —
  a band starting at 50 Hz can let in the ECG's own energy and show a clear
  but slow "rhythm" (~0.2 Hz) that is not the breathing;
- the **sensitivity k** giving one burst per cycle, as regularly as possible
  (*regularity*: the share of intervals within 0.6–1.6× the local median).

The settings chosen are written in the boxes and summarised under them.
Change any and press **Find breaths** to use them as typed; **Auto-tune**
chooses them again. Lower k finds weaker bursts. The CSV gives, per breath, its
onset, peak and end (recording time), duration, interval, rate, whether
it was added by you, the long interval before it and its burst when flagged
(*doubt*, or *in noise*), and whether the breath and the interval
before it are in the analysis.

**Subtract beat** is ticked for breaths found from now on; a session saved
before keeps the blanking it was found with (tick it and **Find breaths**
to change). On synthetic mouse recordings whose breaths are known
(`python tools/breath_bench.py`: 450–700 bpm, weak bursts, pauses, deep
breaths, two movements marked as noise, R peaks jittered by up to 3
samples), it found more of the breaths at every burst size — F1 0.94 vs
0.93 for clear bursts, 0.79 vs 0.54 for medium ones, 0.43 vs 0.24 for faint
ones — and placed them 2–3× closer to the true time. Since movement is left
out automatically and the band must agree with the rhythm most bands find
(the cause of the breathing found at ~40 instead of ~300 on the synthetic
reference recording), the benchmark gives, with the beat subtracted,
F1 0.94 / 0.89 / 0.88 for clear / medium / faint bursts (before: 0.94 /
0.79 / 0.49), and with no movement marked, 0.93 for clear bursts (before:
0.23).

The sampling rate must be at least ~400 Hz (the bursts are above 150 Hz).
Still being developed: check the shaded bursts on your recordings.

**HF power at the breathing rate.** Under anaesthesia mice often breathe
slower than 1.5 Hz (90/min): the respiratory part of HRV is then in the LF
band, and LF, HF and LF/HF do not separate it. The app says so next to LF/HF
once the breaths are found, marks the breathing rate on the PSD plot, and
gives the power of the RR intervals within ± 20 % of the breathing rate (at
least ± 0.1 Hz). The band follows the breathing: each minute has its own rate
and spectrum, and the value is the median of the minutes. The ratio beside it
compares that band with the ones next to it: near 1, there is no breathing
peak and the power is only the background's. It needs 30 s, breaths found over
80 % of the minute, and a breathing rate under half the heart rate. The
**HF at breathing rate** tile says how many minutes were left out for that
last reason, instead of the value simply going missing, and the notes of the
export say it too. LF, HF and LF/HF are not changed.

**Breathing faster than half the heart rate.** One RR interval per beat, so
the RR series is sampled once per beat and cannot carry an oscillation
faster than half the heart rate: a faster one is folded back and counted at a
lower frequency. At 600 bpm the limit is 5 Hz, and a mouse sniffing runs at
6–12 Hz. When the median breathing rate is past that limit the app says so
next to LF/HF and in the Report, and names the frequency the breathing lands
on instead — a peak there, in LF or HF, may be the breathing rather than an
oscillation of its own. No value is changed.

**In Compare segments.** Once breaths are found (on the current peaks), the
Compare segments table gains a **Breathing** section for each segment —
breathing rate (median and mean), breath interval mean / SD / CV / RMSSD,
burst duration and amplitude, breaths and breath events excluded (without
the events you excluded), the HR swing per breath (RSA, in bpm and %), the
HR lag to the breathing rate and their correlation, the HF power at the
breathing rate —
with their Δ % like the other rows, and the exports include them. An interval
counts in a segment when both its breaths lie inside it.

**In the group table.** *Add open recording* (Group tab) writes these
whole-recording Breathing metrics with the other whole-recording metrics,
when the breaths were found on the current peaks: the Group tab's *Whole
recording* analysis compares them between the groups.

## Tips & troubleshooting

- **Something went wrong, or you want to report a bug** — the app keeps a
  log: **⋯ → Open log folder** opens it. Send `ecg.log` (and `ecg.log.1`…
  if the problem is older) with your report. Each start writes the app,
  Python and library versions; every unexpected error is written there
  with its full traceback, even when no dialog was shown (an error repeated
  within a minute is only logged, the status line says so). Location:
  macOS `~/Library/Logs/TomECG`, Windows `%LOCALAPPDATA%\TomECG\Logs`,
  Linux `~/.local/state/tomecg/logs`; five files of 1 MB at most are kept.
  The log holds file paths and messages, no signal data.
- **The standalone app does not start** — run its self-test: it checks the
  libraries, a peak detection, the worker processes and the main window,
  and writes OK / FAIL for each (Windows, in PowerShell in the extracted
  folder: `& ".\Tom ECG Analysis.exe" --self-test --report self_test.txt`;
  macOS: `"/Applications/Tom ECG Analysis.app/Contents/MacOS/Tom ECG Analysis" --self-test`;
  from the code: `python -m ecg --self-test`). On Windows, "Failed to load
  Python DLL … python312.dll" means the extracted folder is incomplete or
  an antivirus removed a file: see the troubleshooting section of
  [packaging/README_BUILD.md](../packaging/README_BUILD.md#dépannage)
  (in French).
- **The trace looks flipped/upside-down where you didn't expect it** —
  the detection pipeline includes an automatic polarity-correction vote
  when filtering is enabled, so it can re-orient the signal for
  detection accuracy. If you specifically want the signal left exactly
  as loaded, turn **Filtering** off (the default) rather than on — raw/
  no-filter mode always leaves polarity untouched.
- **A window/dialog seems to freeze on close** — give background
  operations (Detect Peaks, Analyze, Classify) a moment to finish; the
  header's progress bar and ETA readout show whether something is still
  running.
- **A metric needs a protocol-specific reference range** — the application
  does not currently grade results against selectable experimental contexts;
  compare with validated data appropriate to your strain and protocol.
- **Automated tests do not cover the full GUI** — if something looks
  wrong after an update, cross-check the affected tab's numbers against
  the Report tab or a known-good session file before trusting a new
  result.
