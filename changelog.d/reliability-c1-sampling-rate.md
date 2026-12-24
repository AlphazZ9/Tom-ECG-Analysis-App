### Results
- **A file without its sampling rate is no longer read at the rate of the file opened before.** Some .mat files do not hold their rate. The app then kept the rate of the previous recording, or 2000 Hz, and every interval, heart rate and HRV value was off by the same factor. It now asks for the rate before computing anything and shows the recording duration it makes. A rate entered by hand is stated in the exports (*Sampling rate source*). Files that hold their rate (all .smr files, most .mat files) give the same results as before.

### Changed
- **Sessions of such files saved by an older version** are restored with a warning, and Detect Peaks asks for the rate. *Reset to mouse ECG defaults* leaves the sampling rate alone.
