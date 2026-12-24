### Tools
- **Find past analyses to check again.** `python -m tools.check_past_sessions` lists the saved sessions detected with Filtering ON, or whose .mat file does not hold its sampling rate. It changes nothing.

### For developers
- **Reliability reference.** `python -m tools.reliability_benchmark` scores the five detectors and the HRV on synthetic ECGs whose beats are known, at ±5 and ±10 ms, and compares them with a recorded reference; recordings annotated by hand can be scored too. The defects of the December 2026 audit are tests marked as expected failures. No calculation changes.
