# Changelog

What changed from one version of Tom ECG Analysis to the next, for the people
who use it. Versions are the tags of this repository; the ready-to-run apps of
each are on the [Releases page](https://github.com/AlphazZ9/Tom-ECG-Analysis-App/releases).
Built from the release notes and the pull requests (#n).

A change that can move a result is marked **Results**: re-analyse the
recordings concerned before comparing them with older exports.

## 6.6.0 — 2026-12-26

### Results
- **Invert signal is obeyed by Auto and Wavelet.** Their automatic polarity could turn the trace back after it was inverted by hand. SG + Derivative, Envelope Max and ML already obeyed. Only recordings detected with Invert signal on can change; a session saved with a trace turned back this way says so when it is restored.
- **LF starts at 0.15 Hz by default** (0.4 Hz before), and VLF ends there. LF, LFn, HFn, LF/HF and VLF change; HF, heart rate and time-domain HRV do not. On 14 recordings LF/HF rose by 2 to 57 %. Do not mix values computed with the two bands. Behar et al. 2018 and Baudrie et al. 2007 put this limit at 0.15 Hz in mice.
- A session saved before keeps its values, which read out of date (LF band changed) until recomputed, or until 0.4 Hz is chosen.
- **`.mat` files keep their exact sampling rate.** A rate that is not whole (sample interval of 972 µs: 1028.807 Hz) was rounded to 1029 Hz, so times ran 0.7 s short per hour and HR read 0.02 % high. The signal is now resampled to a round rate (1000 Hz), as already done for `.smr` files. Files at a whole rate do not change.
- A session saved before on such a file opens with its signal, peaks and results as they were. Detect Peaks and Analyze again to get the exact times.

### Added
- **LF band choice.** Rhythm & HRV has an **LF band** selector: LF from 0.15 Hz (default) or from 0.4 Hz. Frequency, Time course, Autonomic, Compare segments and the group tables follow it at their next run; results computed with the other band read out of date.
- **RMSSD limited by the sampling rate.** R is placed to the sample, which raises a very low RMSSD (and SD1). When the excess passes 5 % (RMSSD under 2.3 ms at 1000 Hz, 1.2 ms at 2000 Hz), the app says so, with an estimate, in Rhythm & HRV, the report, exports, Epochs, Sliding and Compare segments. No value changes.
- **LF/HF uncertain on short windows.** When the window is shorter than 10 periods of the LF band's lower bound (67 s from 0.15 Hz, 25 s from 0.4 Hz; Task Force 1996), the app says so next to LF/HF: Rhythm & HRV, report, exports, Epochs, Sliding and Compare segments. No value changes.

### Changed
- **⌘ shortcuts on a Mac.** ⌘O, ⌘S, ⌘R, ⌘E, ⇧⌘E, ⌘Z and ⇧⌘Z work as Ctrl does, which still works; the hints show them. Compare segments stays Ctrl+M: ⌘M minimises the window.
- **References corrected.** Thireau et al. 2008 is Exp Physiol 93(1):83-94, not Am J Physiol 294:H977. References that could not be checked are no longer given for the pNN6 threshold, the wave windows and the demo beat. The glossary says that articles start the mouse LF band at 0.15 or at 0.4 Hz. No value changes.
- **Detection benchmark at ±5 ms.** `python -m tools.detection_benchmark` counts a peak as right within ±5 ms (was ±10 ms, which could not see a J wave taken for the R) and gives F1 at ±10 ms beside it. Its scores are not comparable with those of earlier versions. The app itself does not change.
- **Signal quality says what hinders reading the R peaks.** The 0–100 score and the template correlation plots are replaced by the background noise (% of the R height), the number of artifacts, and the beats possibly missed by the detector. Each place is listed: a click shows it on the trace, where artifacts are shaded. The Quality row under the trace is gone. Exports and the report carry the new values; "Signal quality score" is no longer exported. The correlation of each beat with the mean beat stays in the full Excel / Prism tables and in the RR CSV. No other result changes.

### Fixed
- **Compare segments could freeze the app.** With a quality note (⚠) at the end of a segment's row, the note's width could be set again and again without end, after Compare or while the window was resized. Seen on a Mac.
- **Trackpad zoom on a Mac.** One swipe over a plot zoomed once per event it sent, dozens of times, so the view jumped from one end of the zoom to the other. It now zooms in measured steps, and a sideways swipe neither zooms nor scrolls the page up and down.
- **Right-click on a Mac.** On the tachogram it goes to the next spike (it reset the zoom); in the text tables it opens the copy menu (nothing happened); Ctrl+click on a plot is a right-click (with Edit Peaks it left the beat out instead of adding one). Option+click resets a zoom, a trackpad having no middle button.
- **Aligned text tables on a Mac.** They used a font Macs do not have, replaced by one whose columns do not line up. The floating tips are larger there too.
- **Arrows in the plots on a Mac.** The signs → ↑ ↓ were drawn as empty boxes.
- **One-click launcher on a Mac.** Its first run no longer shows a "usable init.tcl" error when all is well.
- **A page shown again on a Mac** asks to be drawn at once; it could stay empty until the window was redrawn.
- **One render instead of two.** On a slow machine, a plot of a tab just opened could be rendered twice in a row.
- **Memory on a Mac.** Morphology's worker processes are cut to the free memory there too, as on Windows. macOS is asked not to slow the app while it works behind another window.
- **Letters cut at the bottom on a Mac.** The lower part of g, p and y was missing in the tab names, the labels, the check boxes and some buttons.
- SG + Derivative now says when the automatic polarity turned the trace over (Filtering on).
- **A failed filter or detector is said.** When a filter fails, the status line says so and the reports state it as not applied; they used to name it as if it had been. When the Wavelet, SG + Derivative, Envelope Max or ML detector fails, the status line says so instead of "Signal ready — 0 peaks". Results of a session restored that way read out of date. No value changes.
- **A registry that cannot be written is said.** When the list of recent recordings is locked or not writable, Save Session and the training examples say that the list was not updated, and the notes window stays open instead of answering "Notes saved".

## 6.5.0 — 2026-12-24

### Results
- **With filtering on, the intervals are measured on the raw waves.** The filters that help find R peaks reshape the waves around them (NeuroKit's cleaning adds a 20 ms moving average): with filtering on, PR read 24 ms instead of 35 on 15 - STIM OPTO DMX. The P / QRS / T landmarks are now measured on the raw signal with only a 0.5 Hz high-pass (and the notch when on), with the polarity of the detection signal. The exports say which signal under "Delineated on". Unchanged with filtering off (the default).
- **The QRS onset no longer jumps between two troughs.** When two troughs of about the same depth come before R, the QRS now starts at the leading edge of the earliest one, whichever is deeper on a given row. On 15 - STIM OPTO NA (BIP), PR and QRS jumped 4 to 6 ms between two levels in blocks of rows (PR 34 / 40 ms, QRS 14 / 8 ms) on an unchanged beat; they now read 34.0–34.6 ms and 14.1–14.4 ms on every 2-minute window tested, with an IQR of about 0.2 ms.
- **A file without its sampling rate is no longer read at the rate of the file opened before.** Some .mat files do not hold their rate. The app then kept the rate of the previous recording, or 2000 Hz, and every interval, heart rate and HRV value was off by the same factor. It now asks for the rate before computing anything and shows the recording duration it makes. A rate entered by hand is stated in the exports (*Sampling rate source*). Files that hold their rate (all .smr files, most .mat files) give the same results as before.
- **Filtering on no longer applies a human-ECG cleaning.** After the band-pass, the signal went through NeuroKit's cleaning, which smooths over 20 ms, longer than a mouse QRS. Peaks then moved between two waves and beats were lost: RMSSD read 25 ms instead of 1.7 on one recording. *Signal cleaning* is now *none* by default. The five NeuroKit methods stay available, with a note that they are made for human ECG. Results obtained with Filtering off, the default, do not change. A session detected with Filtering on reopens with the cleaning it used: choose *none* and click *Detect Peaks* to detect it again. The *Filters* row of the exports says which cleaning was applied.
- **An interval where the detection missed a beat is left out of heart rate and HRV.** It was counted as one long interval, so a few missed beats were enough to raise SDNN, RMSSD, LF and HF. It is recognised as *Review artifacts* already did: about a multiple of the neighbouring intervals, and an R wave at the expected place. Real pauses and bradycardias stay in the results, and so does an interval whose proposal you refused in *Review artifacts*. No threshold was changed, and the event classification is the same. Recordings without a missed beat give the same results as before.

### Faster
- **Excel exports about 5× faster** on long recordings (the RR and beat
  sheets): each cell's formatting is copied instead of rebuilt. The files
  are the same.

### Tools
- **Find past analyses to check again.** `python -m tools.check_past_sessions` lists the saved sessions detected with Filtering ON, or whose .mat file does not hold its sampling rate. It changes nothing.

### Added
- **Compare segments: Δ % along all the segments in the Prism export.** When every segment is compared with the same reference (Pre against Stim and Post), each main measure also gets a table "Δ % SDNN · all segments": the reference at 0 %, then the other segments in % of it, one row per recording. It draws the Pre / Stim / Post graph with the animals linked, on top of the per-comparison tables.
- **Group tab: the same "Δ % <measure> · all segments" tables**, one row per animal (with "Δ % of reference" ticked and at least 3 segments; " · <group>" added with groups), so the Pre / Stim / Post graphs of the Compare segments template link the animals.
- **Compare segments: the Δ % of the main measures in the Excel and Prism exports.** The workbook has a new **Δ %** sheet after Comparison: one row per main measure (mean HR, mean RR, SDNN, RMSSD, pNN6, LF, HF, LF/HF, SD1, SD2, and PR, QRS and the breathing rate when measured), one column per comparison ("Post vs Pre", following "Δ % against"). The Prism file has the same table, **Δ % (main metrics)**, and one table per measure, **Δ % SDNN**…, one column per comparison: their titles carry no segment name, so one Prism template serves every protocol. The main Excel and Prism exports (Report tab) get them too.
- **Compare segments shows the morphology of each segment.** Besides the
  median PR and QRS, each segment now has its median P, R, S and J wave
  amplitudes (from the PR baseline, in the recording's units), in the
  table, the Δ % and the Excel and Prism exports, in Compare segments and
  the Group tab alike. The T amplitude stays hidden with the QT.
- **Compare segments: reorder the segments and choose their colours.** ▲ / ▼
  on each row move a segment up or down; the table, the comparison text, the
  tachograms, the Poincaré plots and the exports (Excel, Prism, clipboard,
  figures) follow that order at once, without recomputing (the reference
  segment stays the reference). Clicking a segment's coloured square picks its
  colour: one of the six chart-palette colours, any other colour, or Automatic.
  The colour follows in the table, the plots, the saved figures and the group
  Poincaré; a moved segment keeps its colour. Save Session keeps both.
- **Compare segments: the stim time from an annotation.** The **Stim from ▾**
  list (formerly *Stim marker*) now lists the recording's annotations too
  (*Stim #1*, *Stim #2*…), before the Spike2 markers, and follows the
  annotations added after the tab was opened. A configuration saved after
  such a pick remembers it (e.g. the 1st *Stim* annotation): in the next
  mouse, choosing the configuration fills **Stim at** from that mouse's own
  annotation, ready for **Apply**. Older configurations are read as before.
- **Rename or delete an experiment** in the experiment window (shown when a
  recording is opened, or by a click on its name in the header). Renaming
  changes its name and date, and its saved recordings follow (their sessions
  and the registry), so Group → From an experiment… still finds them.
  Deleting takes it out of the list only: no session is deleted.
- **Experiments.** When a recording is opened the app asks which
  experiment it belongs to: one of the experiments it keeps (name and date,
  offered again at every file), a new one, or none for an isolated
  recording. The header shows it (a click changes it) and the session keeps
  it. Group tab → **From an experiment…** (was From saved sessions…) builds
  the group comparison from the saved sessions of its mice. The app writes
  no result file of its own: each result is saved from its tab, where you
  choose.
- **Group tab: every segment against one reference.** *Pre/Post segments*
  has a third mode, **All vs reference**, beside *One pair* and *All pairs*:
  with Pre Stim / Stim / Post Stim, Stim vs Pre Stim **and** Post Stim vs
  Pre Stim are tested (*All pairs* left Post Stim without a partner). Within
  each group, the Friedman test and the one-way RM ANOVA (Greenhouse-Geisser)
  over all the segments, on the animals that have every one (Holm over the
  metrics), then each segment vs the reference (Wilcoxon, paired t beside
  it, Holm over those comparisons); between groups, the change of each
  segment (Mann-Whitney / Kruskal-Wallis, Holm over the metrics) and the
  mixed ANOVA group × segment.
- **Δ % of the reference.** In *All vs reference*, each animal's change as
  a % of its own reference segment, for the comparisons, the between-group
  tests, the figure and extra Prism tables (the Friedman / RM ANOVA stay on
  the values).
- **Figure with every segment.** In *All vs reference*: one panel per group,
  the segments in order, a thin line per animal and the group mean ± SEM.
  Prism gets one table per group and metric with every segment (ready for a
  repeated-measures one-way ANOVA or Friedman in Prism) and the change of
  each segment by group.
- **Group tab: one animal in several conditions.** The Animals list has a
  **Condition** column (DMX, NA, day 1…): the condition of each recording
  when one mouse is recorded more than once. **Conditions from file names**
  fills it from the words that tell a mouse's files apart ("15 - STIM OPTO
  DMX" / "15 - STIM OPTO NA": DMX, NA). **By: Condition** then pairs each
  mouse's recordings across the conditions, the mouse staying the unit
  (before, they were left out as "subject on several rows", or counted as
  two animals). It works on *Pre/Post segments* (one pair or all vs
  reference) and *Whole recording*.
- **Prism tables for conditions**, one row per mouse: per condition and
  metric, every segment side by side; per segment, the conditions side by
  side; the change from the reference by condition. The Statistics
  workbook's *Per animal* sheet has one row per mouse, a column per metric,
  condition and segment.
- **Group tab: the segments from the saved sessions.** **From saved
  sessions…** now fills the *Group* sheet too (one row per mouse, every
  segment), not only the whole-recording and time-course lines: with each
  session's own Compare segments rows, or with a configuration placed at
  each session's stim (its *Stim* annotation, else its Stim at). The
  segments are computed on the beats the session kept, without reopening
  the files. A list then shows, recording by recording, where the windows
  come from or why there are none.
- **Group: choose recordings one by one, or add the segment files of each
  mouse.** The Group table card now has three rows: *Start from* (From an
  experiment…, **Choose recordings…**, Open Excel…), *Add to it* (**Add segment
  files…**, Add open recording…) and *Table* (Reload, Save as Excel…, Close).
  *Choose recordings…* lists every saved session, whatever its experiment,
  to tick one by one (read without opening the files, segments as saved or
  from one configuration for every mouse). *Add segment files…* reads the
  Compare segments result of each mouse exported as Excel into the Group
  sheet, and says when a file's windows differ from the table's (other
  segments, another length or distance apart).
- **Wave amplitudes.** P, R, S and J-wave amplitudes from the PR baseline, in the recording's units, per row (ECG_Intervals) and as medians (Metrics). T amplitude stays hidden with QT. P duration is not measured: there is no validated P end yet.
- **PR and QRS in the comparisons and the time course.** Once the intervals are measured, Compare segments shows the median PR and QRS of each segment, and they go with the other metrics into its export, the Group sheets and the Prism tables (one value per mouse and segment). Epochs gain PR and QRS per epoch (figure, table, Prism), and Event-locked gains PR / QRS before and after each event (on a 1 s grid, judged apart from CSI / CPI).
- **The mean beat shows where the beats were measured.** Morphology & Intervals draws the measured P onset, QRS onset and J point (median of the rows) over the search windows, and a small graph of PR and QRS over time, where a jump stands out.
- **Prism: Grouped tables for the two-way RM ANOVA.** With two groups or
  conditions or more, the Group tab's Prism export (new file or template)
  adds per metric a *Grouped* table, "SDNN (ms) · Grouped": a row per
  segment, a data set per group, a subcolumn per animal titled by it. It is
  the layout of Prism's two-way ANOVA with repeated measures (or its
  mixed-effects model), so the columns no longer need copying by hand. Also
  for the Δ % of the reference (*All vs reference*), *By: Condition* (each
  mouse in the same subcolumn in every condition: repeated measures by both
  factors) and the time course (a row per time bin). The per-group tables
  are kept. Filling a template grows a Grouped table's subcolumns when there
  are more animals than last time.
- **Prism… can fill your last template in one click.** Tick *One click:
  Prism… fills <template> directly* at the bottom of the Prism… menu (Compare
  segments and Group tab): the button then pours the data into the Prism
  template filled last, with its graphs and tests, and only asks where to
  save. Right-click Prism… (Ctrl-click on a Mac) for the menu again. Off by
  default.
- **The app says when HF goes past what the heart rate can carry.** With one RR interval per beat, an oscillation faster than half the heart rate (2.5 Hz at 300 bpm) is counted at a lower frequency. The limit is now shown next to LF / HF, on the PSD plot, in the report, in the Excel and Prism notes and in the Compare segments exports. No value changes.
- **HF power at the breathing rate.** Anaesthetised mice often breathe slower than 1.5 Hz: the respiratory part of HRV is then in LF, not HF. Once the breaths are found, the app says so next to LF / HF, marks the breathing rate on the PSD plot, and gives the RR power within ± 20 % of the breathing rate, minute by minute, with its ratio to the bands beside it. In the Breathing tab, Compare segments, the Group table and the exports. LF, HF and LF/HF do not change.
- **Remove stimulation artifacts** (Filters, off by default). During electrical stimulation, the detectors count some stimulation pulses as beats, and the heart rate reads too high. With this option, Detect Peaks drops the peaks that fall on a pulse of the file's STIM channels (within 1.5 ms) and do not look like the median beat (correlation under 0.7). Premature beats and beats under a pulse stay. The *Filters* row of the exports says how many peaks were removed. It needs a Spike2 file with its STIM channels, and Filtering off. Results are unchanged while the option is off.
- **The app asks before your work is lost.** Opening another recording or
  closing the window now asks *Save the session?* when the recording open
  has peak edits, noisy regions, annotations, breath corrections, a
  comparison or results that its saved session does not hold (Yes saves then
  goes on, No goes on, Cancel stays). Before, they were dropped without a
  word.
- **Save the session when Analyze all ends** (Parameters, *Analyze all
  includes*; off by default).

### Changed
- **Breathing tab help (?) brought up to date**: it now says the tab is
  experimental (sampling rate ≥ ~400 Hz), that movements and gaps of missing
  samples are left out automatically like the noise you mark, that Auto-tune
  keeps only the bands agreeing on the rhythm, what ● / ◆ on the tab head
  mean, that every breath stays in the analysis whatever the doubts, and
  mentions Undo, the Doubts tile and the arrow keys without doubts.
- **Compare segments: the export buttons are easier to read.** Excel… and
  Prism…, the exports the Prism graphs are built from, stand out in blue;
  Copy table and Figures… follow. The buttons are a little wider and further
  apart, under an "EXPORT" heading like the card's title, and Add to group
  table… sits apart, past a thin rule, with a "+". What each button does is
  unchanged.
- **Compare measures the intervals itself.** When the recording's intervals
  are not measured yet, a click on Compare first runs Measure intervals
  (Morphology & Intervals), then the comparison: no need to visit that tab
  beforehand.
- **Compare segments tachograms follow the rows' order**, no longer the
  segments' start time (rows typed in time order look the same as before).
- **Compare segments results are easier to read.** The descriptive block
  statistics (Mann-Whitney p on the block means, one short entry per
  comparison, and why they are descriptive only) moved from above the results
  to a small line under the table and plot; the block means themselves are
  rows of the table. The "Δ % against:" selector now opens the results on its
  own, without repeating the reference beside it. The exports are unchanged.
- **Group: every segment in the figure at once.** With three segments or more,
  *One pair* and *All pairs* drew only the pair tested (two points). The Figure
  card now offers *Pair* / *All segments*: *All segments* (the default) shows
  every segment of the table in order, a square for each group mean ± SEM and a
  thin line per animal, as *All vs reference* does. The tests stay those of the
  pair(s). Saved figures follow the choice.
- **Group tab: the Prism Δ % tables have the same titles as in Compare segments.** With "Δ % of reference" ticked, the per-group, per-segment and Grouped tables are now "Δ % SDNN · Control", "Δ % SDNN (Stim)", "Δ % SDNN · Grouped", "Δ % SDNN · by condition · Grouped" (before: "SDNN (Δ % vs Pre)…"): the reference is no longer in the title (it is in the project notes), so the Δ % graphs of the Prism templates fill whatever the reference is called. A template table is emptied only when it is the Δ % of a main measure or of a metric of the export, never any table whose title starts with "Δ %".
- **The Group tab is set apart from the tabs of the recording open.** It now
  comes last, after Report, behind a vertical rule and on a tinted head, as it
  works on a group table (several recordings) and needs no recording open or
  analysed. Its page opens with an "Across recordings" note saying so (start
  with From an experiment… or Open Excel…) and whether a recording is open;
  Add open recording… is greyed out while none is. The empty figures of the
  other tabs add that the Group tab needs no recording.
- **Opening a file goes straight to the ECG.** The channel that looks most like an ECG opens at once (the status line says which); **Open ▾ > Change channel…** loads another one. The channel list is shown at opening only when no channel looks like an ECG, and then also asks for the experiment, in the same window. The Parameters option "Open the most ECG-like channel directly" is gone: it is now what always happens.
- **Exports look and read the same in every tab.** An EXPORT block with Excel…, Prism… and Copy table; the CSV buttons are called CSV…; the header's Export… opens a short menu (Excel, Prism, PDF report, or choose in the Report tab).
- **Colours for problems only, one blue button per area.** Normal information is no longer orange or red; a Compute button turns grey once its result is up to date; Delete buttons are outlined, not filled red.
- **Readable tables.** The Epoch and Window tables leave out columns with no value and show counts without decimals; the RR distribution shows readable names with units.
- **One word per notion.** "Experiment" everywhere (no more "Project" in the Recording sheet); the "cohort registry" of Time course is the "calibration registry".
- **Parameters holds the app's preferences only** (opening a file, artifacts, Analyze all); analysis settings stay in their tab, with a note saying where.
- **Breathing settings in a menu.** The band, blanking and k settings sit behind "Settings ▾" instead of a row of fields.
- **Compare segments view selector** uses the same pills as the other tabs.
- Small fixes: "SG + Derivative" (no "(10 kHz)"), "Stim from a marker", the RR range in the strip, longer notes wrap instead of being cut.
- **Interval exports for Prism.** The Prism export has PR / QRS as a median per minute (with the rows per minute) instead of a table of every beat: those rows are thousands, and with the rolling median they overlap. The Excel export keeps the rows on ECG_Intervals, adds ECG_Intervals_per_min, and moves the wave positions to ECG_Landmarks.
- **Rows left out as artifacts are named.** The "beats measured" line says how many rows were left out as artifacts (on an anaesthetised mouse, mostly the breaths) and grades its colour on the rows that could be read.
- Morphology & Intervals is simpler: one sentence says what the tab does, then
  **Measure intervals** and **Beats averaged**. The mean beat shows only where
  the beats were measured (P onset, QRS onset, J point) with the PR and QRS
  spans and their medians, no longer the ten search windows. The step chips,
  the duplicate status line and dragging windows on the tab are gone.
- The search windows (former **Landmarks** dialog) move to **Advanced ›
  Search windows…**, with **Fit to this beat**, **Back to defaults**, **Apply
  to this recording** and **Save as default for new recordings**; its buttons
  no longer run off the window and its labels are readable. **Load…**, **Save
  to file…** and **Refine from delineation** are removed. Applying new windows
  measures the intervals again at once.
- **Column plots are narrow, as in Prism.** The interval violins (Morphology &
  Intervals), the dots, before / after lines and all-segments panels of the
  Group tab and the All pairs figure of Compare segments keep a fixed width
  per column instead of stretching over the whole window. The Group tab uses
  the room freed for the metrics after the one chosen (as many as fit, each
  in its own panels); the dots show the mean as a line across them with the
  SEM whiskers. The interval violins have their numbers on their right (n,
  median, IQR, mean ± SD, CV, 2–98 % range) with the landmark definitions,
  the figure is lower, and its y scale no longer flattens a spread of a few
  tenths of a ms into a line.
- The mean / median lines of these plots are thinner (about half), as in
  Prism.
- **Sessions of such files saved by an older version** are restored with a warning, and Detect Peaks asks for the rate. *Reset to mouse ECG defaults* leaves the sampling rate alone.
- **The RR-excluded line counts these intervals** (*across missed beats*). Sessions saved before with such intervals show their HR and HRV as out of date: run Analyze again.

### Fixed
- **Breathing: a breath can be added between two breaths close together.**
  A click near a breath no longer removes it when the click is nearer a
  missed breath's top of the activity, and the reach of a click on a dot
  shrinks as you zoom in (a few pixels around it). An added breath snaps to
  a top of the activity that is not a breath yet, and its burst stops
  halfway to the breaths beside it. Shift+click adds a breath exactly where
  you click, even right next to another one.
- **Breathing: noise stretches come back with a saved session.** They were
  dropped when the session was opened again.
- **Breathing exports, from CatTracker ECG:** breaths found on earlier R
  peaks (out of date, ticked in by hand) no longer go out with a heart rate
  coupling (RSA, lag) computed from the current peaks, and "Found between"
  gives the number of peaks they were found between. With no breath found,
  the Report tab's Breathing line has no Include tick and says there is
  nothing to export.
- **.mat loading, from CatTracker ECG:** unsigned-integer channels are
  auto-selected, and a Spike2 channel's `start` time is no longer read as
  its sample interval.
- **Compare segments: each stim listed once in Stim from ▾.** An annotation
  made from a marker train (*Annotations > Suggest from channels…*) and the
  train itself were listed twice, at the same time. The train now stands
  for both (*STIM SUB 1800.3 s ×80*), found by its marker channel in the
  next recording. An annotation you named yourself (*Stim*) stays, and the
  train at its start is left out. Configurations already saved find their
  stim as before.
- An edit made while a session was being saved no longer counts as saved:
  leaving the recording afterwards still asks to save it.
- **A group table reads "NA" as text.** A condition, group or subject typed
  "NA" (noradrenaline), "N/A" or "null" came back empty from the Excel file.
- **Add segment** no longer creates a segment that starts at the end of the recording: when there is no room left, the new row's times are empty, to be typed.
- **Segment notes** in Compare segments wrap instead of being cut on the right.
- **Stim from** lists a stim once when a key was typed at another channel's train.
- **Prism no longer crashes when it saves a large filled template.** The list
  of the tables filled was written as one long line in the Info sheet, longer
  than Prism 10 can save. Long notes are now cut into several lines.

### For developers
- **Reliability reference.** `python -m tools.reliability_benchmark` scores the five detectors and the HRV on synthetic ECGs whose beats are known, at ±5 and ±10 ms, and compares them with a recorded reference; recordings annotated by hand can be scored too. The defects of the December 2026 audit are tests marked as expected failures. No calculation changes.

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
