### Results

- Breathing: the new **Breath–HR coupling** (0–1) says how alike the heart
  rate's swing is from one breath cycle to the next, with the size of that
  swing (bpm) and where in the cycle the heart rate peaks. It goes with the
  new **HR per breath** view, which averages the heart rate over the breath
  cycle, and the three numbers follow into Compare segments, the Group table
  and every export.

### Tools

- `tools/coupling_bench.py` measures that coupling over a folder of
  recordings, with two controls (the breaths shifted, and the breaths of
  another recording), and writes a CSV.
