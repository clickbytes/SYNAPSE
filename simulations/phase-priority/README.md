# Q-0006 phase-aware shared baseline

The [frozen protocol](protocol.md) gives the four workloads, spacings, allocations and decode quanta. From the repository root:

```text
python simulations/phase-split/run.py
python simulations/phase-priority/run.py
python simulations/phase-priority/check_events.py
python simulations/phase-priority/summarize.py
```

The first generator supplies static H=0 timelines. The second generates shared timelines using operation-boundary events and joins the static results. The verifier steps an independent integer-tick scheduling model for both policies, checking every key and every timestamp. The summary checks the predictions. No random seed is needed.

On 2026-12-15 there were 240 synthetic scenarios and 1440 paired requests. The sufficient first-token condition held in 948 pairs with no earlier split first token. Across the entire grid there were 8 earlier split first tokens and 262 earlier split completions. All spacing-zero pairs had shared first token at or before split first token. In the designated spacing-3, decode-heavy outside-bound example, 3 of 6 split first tokens were earlier. In the designated prefill-heavy burst, the first request completed at 10 split versus 25 shared time units for each of the five quanta. These are counts across deterministic cases, not paired estimates of any hardware population.

The [proof](../../proofs/phase-priority-bound.md) gives a sufficient bound rather than an empirical latency target. Zero switching overhead makes short quanta artificially cheap. The next comparison needs explicit overhead and a tradeoff between prompt service and decode progress.
