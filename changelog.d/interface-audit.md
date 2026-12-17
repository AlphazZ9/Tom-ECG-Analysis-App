### Changed
- **One window when opening a file.** The channel and the recording's experiment are chosen in the same window (no second window for the experiment).
- **Exports look and read the same in every tab.** An EXPORT block with Excel…, Prism… and Copy table; the CSV buttons are called CSV…; the header's Export… opens a short menu (Excel, Prism, PDF report, or choose in the Report tab).
- **Colours for problems only, one blue button per area.** Normal information is no longer orange or red; a Compute button turns grey once its result is up to date; Delete buttons are outlined, not filled red.
- **Readable tables.** The Epoch and Window tables leave out columns with no value and show counts without decimals; the RR distribution shows readable names with units.
- **One word per notion.** "Experiment" everywhere (no more "Project" in the Recording sheet); the "cohort registry" of Time course is the "calibration registry".
- **Parameters holds the app's preferences only** (opening a file, artifacts, Analyze all); analysis settings stay in their tab, with a note saying where.
- **Breathing settings in a menu.** The band, blanking and k settings sit behind "Settings ▾" instead of a row of fields.
- **Compare segments view selector** uses the same pills as the other tabs.
- Small fixes: "SG + Derivative" (no "(10 kHz)"), "Stim from a marker", the RR range in the strip, longer notes wrap instead of being cut.

### Fixed
- **Add segment** no longer creates a segment that starts at the end of the recording: when there is no room left, the new row's times are empty, to be typed.
- **Segment notes** in Compare segments wrap instead of being cut on the right.
- **Stim from** lists a stim once when a key was typed at another channel's train.
