# Two-resource complementarity

[Q-0008](../../questions/Q-0008.md) compares a full-capacity serial policy with a fixed FIFO tandem. Each resource has the same total capacity in both policies. The [frozen protocol](protocol.md) gives the demand and allocation grid. All results are deterministic and in abstract time units.

```console
python simulations/phase-two-resource/run.py
python simulations/phase-two-resource/check_events.py
python simulations/phase-two-resource/summarize.py
```

The generator uses the closed-form burst expression. The independent verifier derives stage times from resource shares and replays FIFO finish events request by request. The summary checks the registered lower bound, equality, bottleneck condition and control comparisons. It found 18 strict saturated improvements among 81 proportional allocations and 14 among 729 fixed allocations on 2026-12-15.

Independent resource allocation and concurrent service within a phase are assumptions. The comparison leaves out handoff, interference, heterogeneous requests, and shared policies that multiplex the phases on complementary resources.
