### Results
- **The stimulation pulses are subtracted before detection.** In a Spike2 file
  with a STIM channel, each pulse is now taken out of the trace before the R
  peaks are looked for, so that the beats under the stimulation are found
  instead of the pulses. **On by default**, set in *Parameters › Stimulation*.
  On ten recordings stimulated at 50 Hz for 10 s, 733 of the 736 hand-checked
  beats of the stimulation are found with 2 false peaks (664 and 84 before),
  and the RMSSD of the stimulation comes down accordingly (one mouse: 32.7 →
  4.9 ms, 4.9 by hand). Files without a STIM channel give the same results. A
  session saved by an earlier version keeps its peaks and results until Detect
  Peaks is clicked again. The *Filters* row of the reports says how many pulses
  were subtracted, or why none was.
