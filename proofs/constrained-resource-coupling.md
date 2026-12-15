# Exact interval with constrained resource shares

Write `Dm = dm + h`. To finish each phase within a given cycle `C > 0`, its compute prefill share must lie in `Ic = [pc/C, 1-dc/C]`, and its memory prefill share in `Im = [pm/C, 1-Dm/C]`. Positivity of every phase demand ensures these nonempty intervals contain only shares in (0, 1).

The intervals are nonempty exactly if `C >= pc+dc` and `C >= pm+Dm`. A pair of points at distance at most `delta` exists exactly if each lower endpoint is at most the other upper endpoint plus `delta`. To see sufficiency, take a common point if the intervals overlap, or their two closest endpoints if they are disjoint. Substitution yields `C >= (pc+Dm)/(1+delta)` and `C >= (pm+dc)/(1+delta)`. The maximum of these four closed lower bounds is feasible and optimal.

At `delta=0`, both resources must have the same prefill share. Giving both share `x` yields stage times `max(pc,pm)/x` and `max(dc,Dm)/(1-x)`, whose maximum is at least their sum of unscaled demands, which is at least the serial baseline `max(pc,pm)+max(dc,dm)`.

For `P=(4,1)` and `D=(1,4)` the bound reduces to `max(5+h,(8+h)/(1+delta))`, since the omitted terms cannot exceed either retained bound. Strictly beating the serial interval 8 requires both `h<3` and `delta>h/8`. Equality in a binding threshold gives equal intervals if the other bound is at most 8.
