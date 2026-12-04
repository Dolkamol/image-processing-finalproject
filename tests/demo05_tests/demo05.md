# demo05: snapshot of the old works/ pipeline

A copy of `works/` as it was before demo03's method replaced it (commit `a6cc8e2`). Every file has `_demo05` added, and the imports are changed so it still runs on its own. The code itself is unchanged.

```bash
python tests/demo05_tests/run_all_demo05.py   # old pipeline; output in tests/demo05_tests/output/
python tests/demo05_tests/check_demo05.py     # old self-check
```

What the old pipeline did: plain ERD% map of one hand → minus head mean, blur 7 × 7, Laplacian on/off → lowest 10% of the **whole head** → close/open → largest region → **strength check** (mean raw ERD% ≤ −10%, otherwise "no hotspot") → nearest C3/C4. It also ran the C3-vs-C4 baseline and a PNG round trip (`imaging/png_io_demo05.py`).

The new `works/` (see `works/docs/`) adds the L/R contrast and the central strip, and drops the strength check, the Laplacian, the baseline and the PNG part.
