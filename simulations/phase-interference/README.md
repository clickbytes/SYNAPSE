# Contention, timed admission and transfer

[Q-0013](../../questions/Q-0013.md) compares one static proportional candidate against a shared scheduler optimized for the same two-request makespan. The [frozen protocol](protocol.md) includes complete serialization among the feasible shared policies.

```console
python simulations/phase-interference/run.py
python simulations/phase-interference/check_events.py
python simulations/phase-interference/summarize.py
```

Independent exact enumeration of time breakpoints and crossings confirms all 48 outcomes on 2026-12-15. The isolated candidate wins 10, ties 2 and loses 36. At 3/4 modeled resource contention loss it loses past 1/12 of additional handoff memory service, despite higher isolated rate during overlap.

The loss is imposed when two admitted jobs both have unfinished work, even if they take turns using the resource. The fixed isolated policy pays only its extra decode memory demand. Neither loss mechanism has been calibrated. The metric is a two-request makespan and does not establish a first-token or tail latency guarantee.
