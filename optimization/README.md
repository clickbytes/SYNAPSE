# Architecture search

Not implemented. M05 random search is the first baseline; then compare seeded evolutionary, Bayesian and reinforcement-learning policies using the same legal genome, objective definitions, workload and registered evaluation and wall-time budgets.

RL state = legal candidate and observed metrics; actions = legal component/parameter changes; reward = normalized objectives with hard rejection of infeasible or incorrect candidates; retain full Pareto vectors and uncertainty instead of only rewards. Separate training/validation, include optimizer compute/energy cost, multiple seeds, duplicates, failed evaluations and ablations. The agent must not read held-out outcomes during optimization. Do not reward fabricated or missing data; no automatic conclusions from a surrogate. Promote promising candidates to higher fidelity, then independently validate.
