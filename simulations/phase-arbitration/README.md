# Local resource arbitration

[Q-0014](../../questions/Q-0014.md) adds a resource-local shared control with explicit switch cost to the contenders in Q-0013. See the [frozen protocol](protocol.md) for all 336 cases.

```console
python simulations/phase-arbitration/run.py
python simulations/phase-arbitration/check_events.py
python simulations/phase-arbitration/summarize.py
```

Independent event calculation of the four nonpreemptive middle-resource order pairs checks the attaining schedule and all reported outcomes. The analytical lower bound covers preemption. The 2026-12-15 deterministic grid has 29 strict isolated wins against the best shared mode, versus 70 on the same grid when the arbitration mode is unavailable.

The mode can avoid co-residency service loss only under the stated exclusive-owner abstraction. The other shared mode can still choose no-extra-cost serial execution. The comparison does not mix modes inside a burst or measure their feasibility and costs on hardware.
