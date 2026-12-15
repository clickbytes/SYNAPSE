# Q-0005 preregistration

This synthetic side investigation uses abstract time and full-resource service units. No input represents a device measurement.

Shared FCFS serves whole requests in arrival order, with prefill work P followed by decode work D on one resource of capacity 1. Static split assigns fraction x to one FIFO prefill server and 1-x to one FIFO decode server. Each stage is nonpreemptive. The decode side serializes handoff work H before decode and uses its own capacity. Tickets enter decode FIFO immediately after prefill. The queues are unbounded. Both emit the first token at prefill completion, before handoff, with zero delivery overhead. Completion follows decode. Equal arrivals retain input order.

## Frozen grid

Use the full Cartesian product below. Every workload has six requests. Arrival for request j, indexed from zero, is j times spacing.

- Ordered (P,D) pairs: (1,1) six times; (1,4) six times; (4,1) six times; and (1,4),(4,1) alternating three times.
- Arrival spacings: 0, 1, 3, 10.
- Fractions x: 1/4, 1/2, 3/4.
- Handoff work H per request: 0, 1/2, 2.

Use exact rational event times. Compare every paired request. Retain all cases and report counts by parameter. No random seed is needed.

## Predictions and outcome rules

1. No split request completes strictly earlier than its shared counterpart. Any verified earlier completion contradicts the prediction. Attempt a proof for arbitrary finite ordered positive P and D, ordered arrivals, x strictly between 0 and 1, and H nonnegative. Check whether each suffix of a completed prefix has enough capacity from its first arrival. If proof fails, narrow the claim to the grid.
2. The burst with (1,4) repeated, x equal to 1/2 and H equal to zero has at least one request with earlier first token in the split policy. The equally specified spacing-10 control has none. Either failed condition contradicts the corresponding prediction.
3. Increasing H cannot advance any completion or change any first-token event on the same split trace. A verified exception contradicts this prediction.

Independently verify grid arithmetic using a different event representation. Treat disagreement as unresolved until diagnosed. The shared policy is a whole-request FIFO control. The investigation cannot rank a split against an optimized shared scheduler or establish physical latency, energy or goodput.
