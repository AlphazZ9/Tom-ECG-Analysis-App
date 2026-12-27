### Added
- **Places to check can be ticked off.** On Signal & Detection, **✓ Checked** (or Space in the list) says that the selected artifact or missed beat was looked at and its peaks are right: it is ticked in the list, its band on the trace turns green, the counts say how many are done, and the next one is shown. Kept with the session. No result changes; to leave a stretch out of HR / HRV, use Mark Noise as before.

### Fixed
- **The Signal quality panel and the RR/HR strip follow Review artifacts.** After beats were removed or added there, they kept the values of the peaks before the review.
- **Beats kept in Review artifacts stay kept.** They no longer count in the button's "Review N artifacts", and opening the review again proposes to keep them instead of removing them. A missed beat refused there is ticked in Places to check.
- **Mark Noise takes a short artifact.** A drag shorter than 50 ms was ignored without a word, so a single spike on a zoomed trace could not be marked. Any drag of a few pixels now counts, and a plain click says that nothing was marked.
