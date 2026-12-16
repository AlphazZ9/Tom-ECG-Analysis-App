### Fixed
- **Breathing exports, from CatTracker ECG:** breaths found on earlier R
  peaks (out of date, ticked in by hand) no longer go out with a heart rate
  coupling (RSA, lag) computed from the current peaks, and "Found between"
  gives the number of peaks they were found between. With no breath found,
  the Report tab's Breathing line has no Include tick and says there is
  nothing to export.
- **.mat loading, from CatTracker ECG:** unsigned-integer channels are
  auto-selected, and a Spike2 channel's `start` time is no longer read as
  its sample interval.
