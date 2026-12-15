# Q-0009 preregistration

Retain the C-0013 two-resource timing model and the C-0014 full-capacity serial denominator. Charge the split an additional h units of memory service per request in decode, with h nonnegative. This cost represents a modeled incremental service claim on the existing decode memory budget. There is no separate link, queue or source-side service. Restrict the prefill compute and memory fractions x_c and x_m by absolute difference at most delta, with zero at complete coupling and one imposing no effective restriction. Use all rates and work in the same abstract units as Q-0008.

## Frozen grid

Cross all 81 Q-0008 demand pairs with h in {0, 1, 2, 3, 4} and delta in {0, 1/5, 2/5, 3/5, 1}. Save a row for each of the 2025 cases containing its exact serial and optimal split interval, one attaining allocation, and the two stage durations. Use rational arithmetic. A separate verifier should check the proposed allocations and minimality for every row using a different construction.

## Predictions

1. Write D_m = d_m+h. The optimum cycle is the maximum of p_c+d_c, p_m+D_m, (p_c+D_m)/(1+delta), and (p_m+d_c)/(1+delta). A feasible strictly faster cycle or an unattainable predicted cycle overturns the corresponding direction.
2. No case strictly beats serial with fully coupled fractions. With zero transfer work and unrestricted fractions, the result recovers Q-0008 for every demand pair.
3. For P=(4,1), D=(1,4), the cycle is max(5+h, (8+h)/(1+delta)). Strict saturated improvement occurs exactly when h<3 and delta>h/8. At h=2 and delta=1/5 the split loses, whereas for delta=2/5 it wins. Any violation overturns the prediction.

An interval comparison addresses saturated homogeneous throughput only. An incremental term on one memory resource may underestimate the cost of a physical transfer. The serial comparison cannot isolate an advantage over a shared runtime that already multiplexes the two phases.
