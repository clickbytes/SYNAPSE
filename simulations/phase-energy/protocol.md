# Q-0017 preregistration

Use the Q-0014 two-request witness with shared loss g=3/4. Both shared modes and the proportional static candidate perform the same base compute and memory work. Charge unit energy per base work unit and one unit of common baseline power over the entire burst. The contention mode has no incremental energy cost after accounting for the stated work and elapsed time. The arbitration mode pays an extra energy e on each local resource ownership change in addition to baseline power during its setup time s. The static candidate pays unit energy per added memory work h per request and extra reserved power r throughout its elapsed burst. These are normalized nonnegative coefficients and common accounting boundaries. They do not represent measured device energy or power.

## Frozen grid and predictions

Cross s in {0, 1, 2, 9/4, 4}, h in {0, 1/24, 1/12, 1/8}, e in {0, 1/8, 1/2, 1}, and r in {0, 1/128, 1/32, 1/8}. Compute all 320 exact cases with elapsed time and energy for each policy, plus the best shared comparison on each metric. Retain all outcomes. Verify the total energy independently by accounting for resource work and ownership transitions.

1. The energy-optimal contention schedule attains its makespan optimum. An arbitration schedule attaining time 13+s also attains its minimum switch count of two and minimizes that mode's energy. After subtracting common base-work energy, static beats both shared policies on energy exactly when `(1+r)*(15+3*h)+2*h < min(61/4,13+s+2*e)`.
2. With s=4, h=0, e=0 and r=1/32, static has shorter elapsed time and higher energy than the best shared choices. With s=1, h=0, e=1 and r=0, static has longer elapsed time and lower energy than the best shared choices.
3. If e=0 and the extra costs are nonnegative, a strict static energy win implies a strict static makespan win. If all extra energy costs and h are zero, both rankings coincide for every s.

A contradictory energy accounting result or a shared schedule with lower energy under these explicit assumptions refutes the corresponding claim. No DVFS, contention-induced power change, idle power gating, cache work change, numerics, temperature or measurements are supplied by this experiment. A real device may have material effects outside this cost law.
