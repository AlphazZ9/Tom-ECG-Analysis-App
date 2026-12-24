### Changed
- **Detection benchmark at ±5 ms.** `python -m tools.detection_benchmark` counts a peak as right within ±5 ms (was ±10 ms, which could not see a J wave taken for the R) and gives F1 at ±10 ms beside it. Its scores are not comparable with those of earlier versions. The app itself does not change.
