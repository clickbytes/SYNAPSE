# Energy accounting for the matched two-request modes

The two requests consume the same 20 units of base useful work. This costs 20 common energy units across the contention mode, arbitration mode and static candidate. Additional transfer service occurs only in the static candidate and costs 2h in this model. Baseline power is charged on the same arrival-to-final-completion interval for each policy.

The C-0029 contention mode has no additional mode-specific energy term. Its minimum energy therefore occurs at the minimum makespan 61/4. The C-0031 arbitration mode starts with both resources owned by prefill. Both resources must eventually serve decode work. Hence at least one ownership change on each resource is necessary. The witness for time 13+s performs exactly these two necessary ownership changes. It attains the timing and switch-count lower bounds simultaneously, so no policy in that mode can have lower energy with nonnegative e.

Subtracting 20 from each minimum energy gives `61/4` for contention and `13+s+2*e` for arbitration. The proportional private reservations incur common baseline power plus r throughout `15+3*h` time, giving residual energy `(1+r)*(15+3*h)+2*h`. Comparison with the smaller shared cost gives the threshold. When e=0, both shared energies after subtraction equal their makespans, and the static residual energy is at least its makespan. A strict energy improvement then requires a strict makespan improvement.

These are normalized costs. Treating contention as pure lost time omits state-dependent power and any additional work, and substituting component telemetry for whole-system energy would change the boundary.
