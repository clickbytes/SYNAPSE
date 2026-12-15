# Changelog

What changed in what a reader is given, by version. Every entry says which way it cut for the hypothesis: `[for]`, `[against]` or `[neutral]`. A reader is told to weigh the authors' judgement by that ratio, and `python research.py stat` counts it. An entry says what was overturned, not only what was added.

Version numbers: `0.Y.Z`, where `Y` is the iteration and `Z` an erratum to it. Whether the formulation in HYPOTHESIS.md changed is not in the number: a decision record says so, and [VERSIONS.md](VERSIONS.md) shows it. `1.0.0` is reserved for the first formulation with explicit assumptions, its core claims derived, and at least one falsifiable prediction that was not put in by hand. Tooling and rules take no number. A version is in progress until this file has a section for it.

## Unreleased

- [against] C-0155 rejects the registered near-KV median gain with two buffers; C-0156 shows weight-local link savings but wider central wins all fresh decode pairs in the analytical model.
- [neutral] C-0157–C-0159 bound shared head capability, demonstrate causal grouped prefill and remove apparent near gains, including feasible separately tuned all-logit schedules.
- [neutral] C-0161 and C-0163 bound scaled service, resource Pareto vectors and conditional pipeline joint numeric rate targets; no calibrated silicon superiority or A2 selection.

- [neutral] C-0164 establishes bitwise synthetic scalar direct packed-coefficient projection, not physical avoidance of decoded transport.

## 0.7.0 (2026-12-15)

- [neutral] C-0149 and C-0150 show that reduced model traffic can coexist with poor interactive service and that the bounded bandit does not beat suspension.
- [neutral] C-0151 through C-0153 reject the predicted two-buffer placement gain and matched four-owner speedup. Long layer-zero checks preserve tolerance, with one distributed FP32 word change.

## 0.6.0 (2026-12-15)

- [neutral] C-0145 and C-0148 verify four private streams under grouping, mixed positions and suspension on the frozen schedules.
- [neutral] C-0146 and C-0147 separate first-response gains from makespan regressions. Interrupting can cost two extra matrix passes.

## 0.5.0 (2026-12-15)

- [neutral] C-0141 through C-0143 show conditional arithmetic rankings and a banked write advantage in isolated service and mapped stack cost.
- [neutral] C-0144 rejects strictly fewer fresh logit misses despite fewer last hidden misses. Both orders pass the logit tolerance.

## 0.4.0 (2026-12-15)

- [neutral] C-0137 shows a projection ranking reversal across bandwidth matches. C-0138 isolates conditional receiver charging.
- [neutral] C-0139 finds a local improvement with balanced FP32 sums. C-0140 rejects a strict reduction in final logit misses on a tie.

## 0.3.0 (2026-12-15)

- [neutral] C-0134 narrows the final layer discrepancy to a sensitivity involving both feed-forward branches.
- [neutral] C-0135 finds the same row multicast minimum on routed validation. Q-learning missed the training optimum in five trials.
- [neutral] C-0136 bounds projection energy without establishing a physical advantage.

## 0.2.0 (2026-12-15)

- [against] C-0133 rejects paid adaptive layout selection on the locked 36-layer sequence. Even the free oracle ties fixed rows.
- [neutral] C-0132 verifies row and column agreement on four positions but records 16 last-layer misses per comparison against FP32.

## 0.1.0 (2026-12-15)

- [neutral] C-0131 rejects a single fastest shortlisted layout across the held-out service grid. Both native Q4_K projections passed the numerical gate. No A2 is selected.
- [neutral] C-0130 compares seven attention and projection organizations and 36 structural configurations. Memory placement reduced communication without guaranteeing lower latency.
- [neutral] C-0124 through C-0129 verify packed forwarding and expose timing and area tradeoffs. Correcting buffer costs reversed the area ordering. The registered input failed its efficiency gate.
- [neutral] C-0094 separates memory-side attention link savings from backing reads. C-0104 checks projection rotation against the FP32 tree.
- [neutral] The executable P1 reference runs 36 Qwen3-4B layers on four positions. C-0085 verifies prompt weight sharing. C-0093 rejects strict FP16 KV equivalence despite unchanged top predictions.


- [neutral] I-0002 replaced the untested endpoint signature with a passing archive audit (C-0080). Its cause remains open.

- [against] C-0078 rejects robust A1 dominance on the S2 test. C-0077 also rejects reference transfer.
- [neutral] C-0075 and C-0076 separate numerical failure at 1152 from ten matched short pairs. C-0072 and C-0073 establish local footprint sensitivity.

- [neutral] I-0001 replaces an untested CPU footprint prediction with two passing blocks (C-0070). No DRAM attribution.

- [neutral] Q-0037 rejects the registered readiness recovery for the adverse recurrence route under the verified highest compute stream priority. C-0068 retains both priority directions and completion vectors.

- [neutral] Q-0036 reproduces the strong recurrence and weak SGEMM route contrasts within the same runner at similar solo envelope scales. C-0067 leaves the operator-specific intervention mechanism open.

- [neutral] Q-0035 reaches the registered first-cycle threshold in both warm-role reversal directions. C-0066 preserves a counterexample to immediate class recovery and localizes most changes to the common envelope.

- [neutral] Q-0034 finds that pair latency improvements can delay the operator that completed first in the serial control. C-0065 retains the completion vectors and tolerance sensitivity.

- [neutral] Q-0033 switches the warmed recurrence timing regime by reversing stream roles twice in the same process. C-0064 establishes reversibility for the measured epochs and leaves immediate transition cost open.

- [neutral] Q-0031 rejects transfer of the strong worker-route signature from the recurrence case to both tested cuBLAS SGEMM sizes. C-0063 preserves the smaller envelope differences under both requested-eight routes.

- [neutral] Q-0032 locates the adverse paired trace delta in the increased compute span. C-0062 establishes a timestamp relationship with no physical stall attribution.

- [neutral] Q-0030 finds that the frozen compute-duration penalty predicts six held-out adverse cells while the memory and pooled penalties fail the registered gate. C-0061 limits the result to this CUDA workload family.

- [neutral] Q-0005 separates first-token timing from completion in a conserved linear FIFO model. C-0004 and C-0005 bound the comparison and motivate a shared phase-aware control. The synthetic result does not adjudicate the hardware hypothesis.
- [neutral] Q-0006 replaces the shared whole-request FIFO control with prefill priority at decode-operation boundaries. C-0007 gives a sufficient first-token bound. C-0008 shows the new control can lose on request completion even while advancing first token.
- [neutral] Q-0007 charges per-fragment decode overhead. C-0010 and C-0012 bound the modeled shared scheduler. C-0011 preserves a counterexample to assuming that each individual first-token time worsens monotonically with overhead.
- [neutral] Q-0008 shows how independent compute and memory partitioning can overturn a single-capacity throughput conclusion. C-0014 gives the exact complementarity condition, and C-0015 checks when a small burst can still lose.
- [neutral] Q-0009 replaces independently selectable shares with a coupling constraint and charges split-only memory work. C-0017 gives the minimum interval and C-0018 shows that coupling alone can reverse the ordering at fixed transfer work.
- [neutral] Q-0010 shows why matching isolated phase times cannot validate a split policy. C-0019 and C-0020 identify what idealized extra timing probes recover and what remains underdetermined.
- [neutral] Q-0011 replaces point-valued probe times with bounded errors. C-0024 identifies exact certificates and C-0025 shows that increasing the width can remove every strict gain certificate in the tested grid.
- [neutral] Q-0012 shows that static separation is unnecessary for the modeled capacity gain over serial execution. C-0026 constructs a shared control that attains the same limit and C-0027 verifies that it can finish a small burst earlier.
- [neutral] Q-0013 identifies a crossover where irreducible shared contention defeats the optimized admission control and static separation can win despite transfer work. C-0029 and C-0030 give the threshold and its sensitivity in the two-request model.
- [neutral] Q-0014 adds local resource arbitration to the shared comparator. C-0031 and C-0032 show that some static wins disappear when the shared runtime can avoid part of the modeled loss.
- [neutral] Q-0016 establishes that makespan alone can eliminate a candidate that remains competitive when both first-token times are included. C-0033 and C-0034 give the exact tradeoff in one declared witness.
- [neutral] Q-0017 shows that a makespan win can disappear when energy costs enter the same-work comparison, and that switching costs can also reverse the ordering in the other direction under the specified model.
- [neutral] Q-0018 shows that replacing heterogeneous requests with their mean can predict a false static gain and can erase burst order effects even when asymptotic intervals agree.
- [neutral] Q-0019 shows that a probe satisfying the nominal timing equations can still falsely reject a modeled gain. C-0044 and C-0045 give a one-sided certificate implication and exact limits under declared cross-effect bounds.
- [neutral] Q-0015 found opposite unprofiled timing outcomes across process blocks and no overlap in six single-pair traces. A common-event submission is insufficient to identify the execution policy in warmed runs.
- [neutral] Q-0020 shows that both slow and fast warmed CUDA process orders exhibit positive observed overlap, but its duration differs sharply. Repeat observations motivate a controlled first-schedule test.
- [neutral] Q-0021 changes the leading interpretation from whole-block order to the first submitted operation. The local copy control also revealed an unsynchronized upload boundary that the next control corrects.
- [neutral] Q-0023 restores correctness by completing the source upload before the local copy. GPU event increments rise with payload in the observed blocks. The preregistered host-timing positivity claim fails in one block.
- [neutral] Q-0022 overturns the first-kernel-kind explanation in the swapped-worker controls. The verified CUDA loading intervention does not remove the association with the first worker.
- [neutral] Q-0024 finds stable device copy increments across host wait policies, but neither policy yields consistently positive subtracted host medians in the observed blocks.
- [neutral] Q-0025 finds that the first-worker timing regime follows logical role across the tested creation and wait orders, weakening those two alternatives.
- [neutral] Q-0026 confirms that the relation between the primer and later compute stream determines the observed fast/slow regime at requested eight connections, and that requesting one suppresses the recorded intersections.
- [neutral] Q-0027 establishes observed NVML counter movement during bounded CUDA loads but rejects the registered consistency premise under variable desktop load.
- [neutral] Q-0028 checks held-out CUDA operator shapes. The maximum and serialized sum models transfer in their matched configurations, while the adverse scaled sum fails on most shapes.
- [neutral] Q-0029 records load-sized counter increases in no-worker placebo windows and keeps worker-attributed energy unresolved.
