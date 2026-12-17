### Added
- **Experiments: a folder per experiment, kept up to date.** When a
  recording is opened the app asks which experiment it belongs to (an
  existing one, a new one with its name and date, or none for an isolated
  recording; an existing folder with a folder per mouse can be used, and a
  recording kept in it is put in it without asking); the header shows it, a click changes it, and the session
  keeps it. **Save results** (new, header or Ctrl+Shift+S; apart from Save
  Session, which keeps your work and writes no result file) then writes, in the experiment's folder, the
  recording's own files in a folder per mouse (<subject> <sex>/, or the
  recording's own folder when it lies in the experiment: .xlsx and .pzfx, the
  Report tab's exports), adds it to the experiment's group file (whole
  signal) and, after a comparison, to the file of its segmentation (one per
  Compare segments configuration), ready for the Group tab and Prism. The
  mouse's own comparison gets a file per comparison too (... - segments
  <configuration> (stim <t> s), in the mouse's folder), and every file is written in Excel and in
  Prism (.pzfx), the group and segmentation ones included.

### Faster
- **Excel exports about 5× faster** on long recordings (the RR and beat
  sheets): each cell's formatting is copied instead of rebuilt. The files
  are the same.

### Fixed
- An edit made while a session was being saved no longer counts as saved:
  leaving the recording afterwards still asks to save it.
