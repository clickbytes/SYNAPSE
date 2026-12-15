# Heterogeneous FIFO workloads

[Q-0018](../../questions/Q-0018.md) compares per-request work with the coordinatewise mean-work surrogate over the [frozen grid](protocol.md).

```console
python simulations/phase-heterogeneity/run.py
python simulations/phase-heterogeneity/check_events.py
python simulations/phase-heterogeneity/summarize.py
```

Independent checks verified all 480 cells on 2026-12-15. The primary scheduler uses FIFO events. The independent computation takes maxima over prefill prefixes and decode suffixes. The two-request order changes makespan from 12 to 18 in one matched control without changing the mean work or asymptotic interval. In a separate control, a mean model predicts a gain that no fixed allocation achieves on the actual mixture against actual serial service.

The proof concerns deterministic periodic bursts at fixed shares and constant phase work. Heterogeneous arrivals and adaptive schedules require individual traces and separate validation.
