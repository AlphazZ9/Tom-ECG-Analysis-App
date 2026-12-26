### Results
- **LF starts at 0.15 Hz by default** (0.4 Hz before), and VLF ends there. LF, LFn, HFn, LF/HF and VLF change; HF, heart rate and time-domain HRV do not. On 14 recordings LF/HF rose by 2 to 57 %. Do not mix values computed with the two bands. Behar et al. 2018 and Baudrie et al. 2007 put this limit at 0.15 Hz in mice.
- A session saved before keeps its values, which read out of date (LF band changed) until recomputed, or until 0.4 Hz is chosen.

### Added
- **LF band choice.** Rhythm & HRV has an **LF band** selector: LF from 0.15 Hz (default) or from 0.4 Hz. Frequency, Time course, Autonomic, Compare segments and the group tables follow it at their next run; results computed with the other band read out of date.
