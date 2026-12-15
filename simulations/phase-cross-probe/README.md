# Cross-effects in phase rate probes

[Q-0019](../../questions/Q-0019.md) compares exact orthogonal inverse assumptions with declared non-target slowdown bounds. See the [frozen protocol](protocol.md) for all 2025 cases.

```console
python simulations/phase-cross-probe/run.py
python simulations/phase-cross-probe/check_events.py
python simulations/phase-cross-probe/summarize.py
```

Independent max-breakpoint inversion checks all 2025 cases on 2026-12-15. Assuming orthogonality certifies 27 false non-gains and marks 261 observations inconsistent. The bounded inverse returns 326 unresolved comparisons, and its decisive labels agree with the generating work. The false rejection can occur even when the bottleneck order is correct and the observed timings fit the nominal model exactly.

The wrong-result direction depends on an exact target effect, an exact baseline and a non-target slowdown with no speedup. It supplies no calibration or device-specific uncertainty.
