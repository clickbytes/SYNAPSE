# Identification from phase timings

The [frozen protocol](protocol.md) for [Q-0010](../../questions/Q-0010.md) uses exact timings and ideal perturbations of only one normalized resource rate at a time.

```console
python simulations/phase-identification/run.py
python simulations/phase-identification/check_events.py
python simulations/phase-identification/summarize.py
```

Isolated phases with equal times can come from different work mixes. At r=2 the probes determine whether phases have opposite strict bottlenecks, but the constrained split with incremental memory work still has indistinguishable cases with opposite gain decisions. At r=4 signatures identify all 81 grid points. The bound depends on the finite domain. The [proof](../../proofs/phase-timing-identification.md) constructs a timing collision for any finite r on unrestricted positive work.

The timing model assumes noiseless observations, fixed work and no change to the other rate. A physical calibration should collect clean phase timers separately from profiler counters, use matched inputs and validate a perturbation against positive and negative controls before fitting any demand.
