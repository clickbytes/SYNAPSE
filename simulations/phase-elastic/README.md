# Elastic shared phase execution

[Q-0012](../../questions/Q-0012.md) uses the [frozen protocol](protocol.md) to compare a static pinned allocation, elastic lending at the same shares, and full-capacity serial execution.

```console
python simulations/phase-elastic/run.py
python simulations/phase-elastic/check_events.py
python simulations/phase-elastic/summarize.py
```

Independent event implementations confirm the finite-burst control and all 2430 grid rows on 2026-12-15. All burst makespans strictly improve over the matched static allocation. The complementary two-request witness takes 13 abstract units under elastic lending, 15 under static split and 16 under serial execution. The grid also finds 360 earlier elastic makespans than serial and no later elastic makespans. That last grid comparison is exploratory and has no general proof here.

The scheduler has one head per FIFO phase and no lending overhead, contention loss or data transfer costs. This test separates the effects of overlap and static reservation within this model. It does not establish that a specific GPU can guarantee the same service rates under concurrency.
