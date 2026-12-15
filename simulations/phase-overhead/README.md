# Q-0007 decode fragment overhead

See the [frozen protocol](protocol.md) for all parameters, the difference from Q-0006, and the outcome rules. From the repository root, after regenerating the Q-0005 and Q-0006 CSVs:

```text
python simulations/phase-overhead/run.py
python simulations/phase-overhead/check_events.py
python simulations/phase-overhead/summarize.py
```

The operation-boundary calculation reuses the Q-0006 shared scheduler with a fixed per-fragment cost. The independent integer-tick simulation checks canonical keys, timing and decode-fragment counts. The summary checks the registered inequalities, simultaneous-burst account, paired witness and overlapping zero-overhead rows.

On 2026-12-15 all 5764 paired rows verified, including four witness rows. The sufficient condition applied to 2730 paired rows. Overlapping zero-overhead comparisons matched all 1152 rows from Q-0006. In the two-request witness, raising fragment overhead from 0 to 1 abstract time unit moves the first decode-operation boundary from time 3 to time 4. At h=0, the request arriving at 7/2 waits for the next boundary at time 5. At h=1, it catches the boundary at time 4. Its first-token event is at time 5 instead of 6, even though final completion moves from 10 to 14. These times are from the first request's arrival on the common synthetic clock.

The [proof](../../proofs/phase-overhead-bound.md) gives a sufficient bound and an exact simultaneous-burst formula. The witness is a scheduling-boundary effect on one request. It gives no evidence that larger real overhead helps sustained performance or energy.

Both implementations use maximal fragments with a final remainder. This makes the fragment-count prediction well defined. The preregistration stated the cap and the predicted ceiling count. The blocking bound alone needs only the cap.
