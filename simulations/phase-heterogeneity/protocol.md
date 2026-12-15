# Q-0018 preregistration

Retain the C-0013 zero-overhead static two-resource FIFO tandem with a fixed allocation for all requests. Each two-request pattern is repeated m times in a simultaneous burst released from empty. Both phase work vectors may differ by request. Use the same input sequence for the full-resource serial control. Compare with a mean-vector surrogate that uses the coordinatewise mean phase work of the pattern for all requests. Record the synthetic mean-vector estimate separately from the exact per-request computation.

## Frozen grid

Use the four types:

| Type | Prefill | Decode |
| --- | --- | --- |
| A | (4,1) | (1,4) |
| B | (3,4) | (4,3) |
| C | (1,1) | (4,4) |
| D | (4,4) | (1,1) |

Use all 16 ordered pairs from these types, m in {1,2,8}, and each of the nine independent prefill share pairs from {1/4,1/2,3/4} squared, plus the single labeled proportional allocation computed on the mean vectors. Retain all 480 exact cells. Record the mean-vector and heterogeneous saturated split intervals, the serial interval on the actual mix, and the actual and mean-vector split makespans. Check finite burst schedules independently with an alternative expression.

## Predictions

1. The actual asymptotic interval is the larger of the mean individual stage durations. Interchanging the order within each pair does not change it. Taking the maximum after averaging work vectors instead of averaging each phase's maximum service time cannot yield a strictly larger interval at the same shares.
2. The A,B mean-vector surrogate predicts that proportional splitting strictly improves the serial interval on the surrogate. Yet over all positive fractional allocations, the best actual static interval for A,B is 8, tying actual serial. With shares (1/2,1/2), the surrogate reports 7 versus actual 8.
3. C,D and D,C at shares (1/2,1/2) both have asymptotic interval 5. Their makespans for m periods are `10*m+2` and `10*m+8`, respectively. The mean vectors fail to distinguish these orders.

A contradiction to any exact ordering or a feasible faster static interval for the A,B control falsifies the corresponding prediction. The experiment is confined to the fixed-share FIFO policy, repeat patterns, and the concurrent service assumptions of C-0013. It does not extrapolate to changing batch shape, arbitrary arrival distributions or adaptive dispatch.
