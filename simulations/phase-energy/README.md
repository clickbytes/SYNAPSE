# Equal-work energy sensitivity

[Q-0017](../../questions/Q-0017.md) evaluates the [frozen energy grid](protocol.md) for identical base work and explicit incremental costs.

```console
python simulations/phase-energy/run.py
python simulations/phase-energy/check_events.py
python simulations/phase-energy/summarize.py
```

Independent accounting verifies all 320 exact cases. Static scheduling wins time and loses energy in 40 cases and loses time and wins energy in 6 cases on 2026-12-15. It wins both metrics in 24 cases. Each shared metric uses its own best available mode. The comparison assumes identical per-work energy within the common boundary and assigns mode-specific overheads explicitly. The model contains no watts, joules or energy-per-token measurements.
