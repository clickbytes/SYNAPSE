# What the ideal probes distinguish

Let `t=max(c,m)`, `tc=max(r*c,m)` and `tm=max(c,r*m)`, with positive demands and `r>1`. If `c>m`, then `tc=r*c` exceeds both `c` and `r*m` and therefore exceeds `tm`. If `m>c`, reverse the roles. If `c=m`, both probes return `r*c`.

If `tc>t`, the unperturbed `m<=t` cannot be the maximizing term, so `c=tc/r`. Otherwise `tc=t` and `0<c<=t/r`. The same reasoning applies to `m` with `tm`. At least one demand is recovered exactly because an initially maximizing demand becomes `r*t>t` under its probe. When a demand is censored, the other demand must equal `t`, and all values of the censored demand in `(0,t/r]` give the same three timings.

On the finite grid all work is at least 1 and at most 4. At `r=4`, `r*c>=m` and `r*m>=c` in every phase. Dividing the respective observed times by 4 therefore recovers both demands, even when the two terms tie. For any finite `r>1`, both `(1/(2*r),1)` and `(1/(3*r),1)` give `(t,tc,tm)=(1,1,r)` on an unrestricted positive domain.
