# Bounded probe error

[Q-0011](../../questions/Q-0011.md) treats the four perturbed timings as deterministic intervals and the two baseline timings as exact. The [frozen protocol](protocol.md) varies probe strength and observation width over 972 cases. The hidden demands remain continuous within [1,4] when inverting observed timing.

```console
python simulations/phase-robustness/run.py
python simulations/phase-robustness/check_events.py
python simulations/phase-robustness/summarize.py
```

The independent checker enumerates original max-expression breakpoints on both possible baseline faces. The generator instead intersects coordinate intervals directly. Both recover the attainable extrema used in the decision.

Under perfect r=2 observations, 12 of 81 cases are unresolved over the continuous feasible work domain. In Q-0010, 4 of 49 signatures were ambiguous over the earlier finite enumeration. These denominators and inference domains differ. Q-0011 also uses deterministic width scenarios, which need measured justification before deployment.
