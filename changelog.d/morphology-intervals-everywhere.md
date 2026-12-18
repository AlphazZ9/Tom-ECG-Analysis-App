### Added
- **PR and QRS in the comparisons and the time course.** Once the intervals are measured, Compare segments shows the median PR and QRS of each segment, and they go with the other metrics into its export, the Group sheets and the Prism tables (one value per mouse and segment). Epochs gain PR and QRS per epoch (figure, table, Prism), and Event-locked gains PR / QRS before and after each event (on a 1 s grid, judged apart from CSI / CPI).
- **The mean beat shows where the beats were measured.** Morphology & Intervals draws the measured P onset, QRS onset and J point (median of the rows) over the search windows, and a small graph of PR and QRS over time, where a jump stands out.

### Changed
- **Interval exports for Prism.** The Prism export has PR / QRS as a median per minute (with the rows per minute) instead of a table of every beat: those rows are thousands, and with the rolling median they overlap. The Excel export keeps the rows on ECG_Intervals, adds ECG_Intervals_per_min, and moves the wave positions to ECG_Landmarks.
- **Rows left out as artifacts are named.** The "beats measured" line says how many rows were left out as artifacts (on an anaesthetised mouse, mostly the breaths) and grades its colour on the rows that could be read.
