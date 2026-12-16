### Added
- **Group tab: one animal in several conditions.** The Animals list has a
  **Condition** column (DMX, NA, day 1…): the condition of each recording
  when one mouse is recorded more than once. **Conditions from file names**
  fills it from the words that tell a mouse's files apart ("15 - STIM OPTO
  DMX" / "15 - STIM OPTO NA": DMX, NA). **By: Condition** then pairs each
  mouse's recordings across the conditions, the mouse staying the unit
  (before, they were left out as "subject on several rows", or counted as
  two animals). It works on *Pre/Post segments* (one pair or all vs
  reference) and *Whole recording*.
- **Prism tables for conditions**, one row per mouse: per condition and
  metric, every segment side by side; per segment, the conditions side by
  side; the change from the reference by condition. The Statistics
  workbook's *Per animal* sheet has one row per mouse, a column per metric,
  condition and segment.

### Fixed
- **A group table reads "NA" as text.** A condition, group or subject typed
  "NA" (noradrenaline), "N/A" or "null" came back empty from the Excel file.
