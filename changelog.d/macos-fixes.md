### Changed
- **⌘ shortcuts on a Mac.** ⌘O, ⌘S, ⌘R, ⌘E, ⇧⌘E, ⌘Z and ⇧⌘Z work as Ctrl does, which still works; the hints show them. Compare segments stays Ctrl+M: ⌘M minimises the window.

### Fixed
- **Trackpad zoom on a Mac.** One swipe over a plot zoomed once per event it sent, dozens of times, so the view jumped from one end of the zoom to the other. It now zooms in measured steps, and a sideways swipe neither zooms nor scrolls the page up and down.
- **Right-click on a Mac.** On the tachogram it goes to the next spike (it reset the zoom); in the text tables it opens the copy menu (nothing happened); Ctrl+click on a plot is a right-click (with Edit Peaks it left the beat out instead of adding one). Option+click resets a zoom, a trackpad having no middle button.
- **Aligned text tables on a Mac.** They used a font Macs do not have, replaced by one whose columns do not line up. The floating tips are larger there too.
- **Arrows in the plots on a Mac.** The signs → ↑ ↓ were drawn as empty boxes.
- **One-click launcher on a Mac.** Its first run no longer shows a "usable init.tcl" error when all is well.
- **A page shown again on a Mac** asks to be drawn at once; it could stay empty until the window was redrawn.
- **One render instead of two.** On a slow machine, a plot of a tab just opened could be rendered twice in a row.
- **Memory on a Mac.** Morphology's worker processes are cut to the free memory there too, as on Windows. macOS is asked not to slow the app while it works behind another window.
- **Letters cut at the bottom on a Mac.** The lower part of g, p and y was missing in the tab names, the labels, the check boxes and some buttons.
