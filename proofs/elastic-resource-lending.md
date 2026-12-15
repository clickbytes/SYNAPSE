# Idle-resource lending and static FIFO reservations

Each active FIFO head receives its reserved rate or more on any resource on which its work is unfinished. The phase therefore takes no longer after dispatch than it would at the constant reserved rates. This bound holds even if the other phase starts or finishes while the head is active.

At prefill, the first dispatch uses the same arrival for both schedulers. Later dispatch is the maximum of the same request arrival and the previous prefill finish. If the previous elastic finish is at most the static finish, the elastic dispatch is at most the static dispatch. Together with the duration bound this proves prefill finish dominance by induction. At decode, use the already dominated prefill finish as the arrival and repeat the same induction over decode finishes. The argument works with different work per request and arbitrary FIFO arrivals under the idle lending and reservation assumptions.

For homogeneous simultaneous bursts with n requests, at least `n*M` time is necessary, where `M=max(pc+dc,pm+dm)` is the maximum total work on a resource per request. At the proportional shares, C-0014 gives both fixed stage times equal to M and the static burst duration `(n+1)*M`. Elastic lies between these two bounds. Dividing by n and letting n grow proves a limit equal to M.

The comparison depends on both policies having the same effective capacity and the guarantee holding even while jobs overlap. It establishes an achievable shared control in the abstract model.
