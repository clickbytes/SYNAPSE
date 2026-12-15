# Capacity and finite bursts in a static two-stage pipeline

Let (p_k,d_k>0) be prefill and decode work for the same request on resource (k), for each of the two unit-rate resources. Give prefill fraction (x_k) and decode (1-x_k), with fractions strictly between zero and one. The stage times are (A=\max_k(p_k/x_k)) and (B=\max_k(d_k/(1-x_k))).

Any sustained cycle (C=\max(A,B)) satisfies (p_k\le x_k C) and (d_k\le(1-x_k)C). Adding gives (C\ge p_k+d_k) for each resource. With (x_k=p_k/(p_k+d_k)), both phases need time (p_k+d_k) on resource (k), and hence (A=B=\max_k(p_k+d_k)). This attains the lower bound.

The serial interval is (S=\max_k p_k+\max_k d_k). Each sum (p_k+d_k\le S), with equality exactly when resource (k) attains both maxima. Thus strict improvement requires opposite strict bottlenecks in this two-resource case.

From empty with (n\ge1) simultaneous requests, request (j) leaves prefill at (j A), and its decode completion is (\max(jA,D_{j-1})+B), where (D_0=0). Induction gives (D_j=A+B+(j-1)C=jC+\min(A,B)). Serial completes the same burst in (nS). A strict gain requires (C<S) and occurs exactly if (n(S-C)>\min(A,B)). Proportional shares minimize the steady-state interval. The burst statement applies to any fixed allocation at its own stage times.
