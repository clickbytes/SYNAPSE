# Resource coupling and transfer work

[Q-0009](../../questions/Q-0009.md) tests how a limit on the gap between compute and memory shares and incremental decode memory work affect optimal tandem throughput.

```console
python simulations/phase-coupling/run.py
python simulations/phase-coupling/check_events.py
python simulations/phase-coupling/summarize.py
```

See the [frozen protocol](protocol.md) for all 2025 points. All 405 perfectly coupled cases tie or lose against full-capacity serial execution. For the main witness, h = 2 gives a strict loss at delta = 1/5 and a strict win at delta = 2/5. These are service-time comparisons in abstract units. The grid weighs each case equally by construction.

The model does not resolve capacity, topology, transfer overlap, scheduling interference or numerical quality. Its resource-share cap is a hypothesis about controllability. The throughput interpretation assumes homogeneous saturated demand.
