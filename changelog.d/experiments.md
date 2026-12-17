### Added
- **Experiments.** When a recording is opened the app asks which
  experiment it belongs to: one of the experiments it keeps (name and date,
  offered again at every file), a new one, or none for an isolated
  recording. The header shows it (a click changes it) and the session keeps
  it. Group tab → **From an experiment…** (was From saved sessions…) builds
  the group comparison from the saved sessions of its mice. The app writes
  no result file of its own: each result is saved from its tab, where you
  choose.

### Faster
- **Excel exports about 5× faster** on long recordings (the RR and beat
  sheets): each cell's formatting is copied instead of rebuilt. The files
  are the same.

### Fixed
- An edit made while a session was being saved no longer counts as saved:
  leaving the recording afterwards still asks to save it.
