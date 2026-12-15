### Changed
- **Opening a file asks which channel to analyse.** No channel named "ECG"
  is looked for any more: the app lists the file's channels, the analysable
  ones to pick from (rate, duration, and "looks like an ECG" on the one that
  does, ticked first; the last channel chosen is ticked when the file has
  it), the others greyed out with the reason (empty input of a few ADC
  steps, flat, under 5 s). A file with a single analysable channel takes it
  without asking. A saved session reopens on its own channel.
  **Parameters → File & Subject → Open the most ECG-like channel directly**
  (off by default, remembered) skips the question: the channel that looks
  like an ECG opens at once, said on the status line (the list is still
  shown when no channel looks like one). **Choose…**
  beside Channel (it replaces List…) loads another channel of the open
  file. Results unchanged for a given channel.
