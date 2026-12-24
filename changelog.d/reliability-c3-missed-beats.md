### Results
- **An interval where the detection missed a beat is left out of heart rate and HRV.** It was counted as one long interval, so a few missed beats were enough to raise SDNN, RMSSD, LF and HF. It is recognised as *Review artifacts* already did: about a multiple of the neighbouring intervals, and an R wave at the expected place. Real pauses and bradycardias stay in the results, and so does an interval whose proposal you refused in *Review artifacts*. No threshold was changed, and the event classification is the same. Recordings without a missed beat give the same results as before.

### Changed
- **The RR-excluded line counts these intervals** (*across missed beats*). Sessions saved before with such intervals show their HR and HRV as out of date: run Analyze again.
