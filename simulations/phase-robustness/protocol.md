# Q-0011 preregistration

Retain the C-0013 phase timing model and known policy parameters h=2 and delta=2/5 from Q-0010. Generate synthetic observations from the 81 work pairs using {1,2,4} in each coordinate. Invert observations over the continuous work domain [1,4] for each coordinate. Treat each phase's unperturbed time as exactly known, and each of its two measured ideal-probe times as an interval of half-width e around the exact synthetic timing. These credible sets are deterministic error bounds, with no sampling distribution or confidence-level interpretation. Probe factors r are 2 and 4 and half-widths e are {0, 1/4, 1/2, 1, 2, 4}.

## Frozen experiment

For each of 972 workload, probe factor and width combinations, retain the exact minimal and maximal C-0017 split interval consistent with the observations, along with the exact serial interval. Report gain when the maximal feasible interval is strictly less than serial, no gain when the minimal feasible interval is at least serial, and unresolved otherwise. Retain all outcomes. Verify the extrema independently using a different construction over the continuous feasible sets.

## Predictions

1. The predicted exact interval of the original work lies within the recovered lower and upper bounds in every cell. Each decisive result agrees with the exact-work classification.
2. With increasing e at fixed work and r, an unresolved case stays unresolved. A gain or no-gain classification can become unresolved and cannot change directly to its opposite. At e=0 and r=4 every case is decisive.
3. For P=(4,1), D=(1,4), the r=2 exact-observation case is unresolved under these policy parameters. At r=4 and e=1 the same case is a gain. At r=4 and e=4 it becomes unresolved since its observations also admit P=(4,2), D=(1,4), which ties serial.

A feasible point outside the returned interval or an infeasible endpoint overturns the corresponding bound. The experiment assumes exact base time, fixed phase demands, fixed coupling and transfer work, independently controllable rates, and known timing envelopes. A physical measurement must justify any such envelope and validate the ideal probe model before using this rule.
