### Changed
- **⌘ shortcuts on a Mac.** ⌘O, ⌘S, ⌘R, ⌘E, ⇧⌘E, ⌘Z and ⇧⌘Z work as Ctrl does, which still works; the hints show them. Compare segments stays Ctrl+M: ⌘M minimises the window.

### Fixed
- **Trackpad zoom on a Mac.** One swipe over a plot zoomed once per event it sent, dozens of times, so the view jumped from one end of the zoom to the other. It now zooms in measured steps, and a sideways swipe neither zooms nor scrolls the page up and down.
- **Right-click on a Mac.** On the tachogram it goes to the next spike (it reset the zoom); in the text tables it opens the copy menu (nothing happened); Ctrl+click on a plot is a right-click (with Edit Peaks it left the beat out instead of adding one). Option+click resets a zoom, a trackpad having no middle button.
- **Aligned text tables on a Mac.** They used a font Macs do not have, replaced by one whose columns do not line up. The floating tips are larger there too.
- **A page shown again on a Mac** asks to be drawn at once; it could stay empty until the window was redrawn.
- **One render instead of two.** On a slow machine, a plot of a tab just opened could be rendered twice in a row.
- **Memory on a Mac.** Morphology's worker processes are cut to the free memory there too, as on Windows. The standalone app is no longer slowed by macOS while it works behind another window.
