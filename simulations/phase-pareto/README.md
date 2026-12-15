# Deadline-constrained phase comparison

[Q-0016](../../questions/Q-0016.md) extends the same two-request witness to a three-dimensional objective. See the [frozen protocol](protocol.md) for all six scenarios.

```console
python simulations/phase-pareto/run.py
python simulations/phase-pareto/check_events.py
python simulations/phase-pareto/summarize.py
```

Independent replay over affine intervals checks admission orientation, resource priorities and deadlines. The separate analytical bound covers partial service. In the witness at h=7/80, the static candidate loses by 1/80 of a modeled time unit on makespan but retains a 3/80 lead in second prefill over every deadline-compatible shared point. First prefill is earlier under the shared control. There is no physical latency measurement and the tradeoff concerns only the declared policy families.
