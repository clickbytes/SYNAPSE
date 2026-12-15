# Q-0005 phase separation

See the [frozen protocol](protocol.md) for all parameters and prediction criteria. The initial local model uses exact fractions and abstract time. Run from the repository root:

```text
python simulations/phase-split/run.py
python simulations/phase-split/check_events.py
python simulations/phase-split/summarize.py
```

The first command regenerates the request-level CSV. The second runs an independent integer-tick FIFO simulation and compares all four event boundaries for every input. The third checks the three predictions and summarizes outcomes. No random seed, runtime package or physical hardware input is used.

On 2026-12-15 there were 144 synthetic cases and 864 paired requests. Split advanced first token in 183 pairs and advanced completion in none. The designated decode-heavy burst advanced first token in five of six requests. The paired sparse control advanced none. Across all fixed workload, spacing and allocation groups, increasing the modeled handoff never changed first-token time or advanced completion. Counts over the grid have no inferential interpretation as probabilities of hardware behavior.

The general FIFO completion ordering is supported by the [proof](../../proofs/phase-split-completion.md). The burst is an existence result compared with shared whole-request FIFO. A shared phase-aware scheduler is the next comparison.
