# Draft initial formulation — for adoption in ResearchGraph

This is a proposal, not the current approved HYPOTHESIS.md or a research finding. The local agent must resolve the initial formulation question with the author, create assumption and conjecture records using the native CLI, and record the adoption decision before running experiments.

## Statement

Within a specified consumer inference workload distribution, a physically realizable programmable compute/memory architecture may offer a Pareto improvement over an optimized conventional CPU/GPU/SoC baseline through joint optimization of data movement, arithmetic, scheduling, memory hierarchy and packaging, without reducing model quality or violating latency, cost, power, size, reliability and programmability constraints.

The project seeks evidence for or against this bounded statement, not an absolute optimum. Processing-in-memory, heterogeneous engines, dataflow, and custom ISA are candidates, not required conclusions.

## Definitions and scope

- Initial workload: local inference, batch 1, dense decoder-only language models, separate prefill and decode. Expand later to batch 4/8, long context, MoE, SSM, vision and non-transformers.
- Comparison: identical weights, tokenizer, quantization and evaluation inputs; report any deviation as a different experiment. CPU/GPU/SoC references are optimized and measured where available. Hardware not available locally is reported separately as literature/specification evidence.
- Feasibility: implementable technology, memory capacity/bandwidth, silicon area, packaging, timing, power and thermal budgets, host/system overhead, reliability and cost bounds.
- Pareto improvement: no worse on all declared constrained objectives and strictly better on at least one, under matching workload and quality. Report uncertainty; do not collapse everything into a single reward.
- Provisional target for a compact consumer candidate: >=1.5x tokens/joule and >=0.9x decode throughput relative to the selected comparable reference, with comparable quality and bounded whole-system cost and thermal/size constraints. These are design targets, not observations; preregister exact comparators, confidence rules and limits before testing.

## Assumptions to record separately

A1: Reference workloads represent the stated consumer use case, not all AI.
A2: Measured baselines and calibration are valid only within their hardware/software/operating-point domain.
A3: Parameterized physical models require independent evidence and uncertainty bounds; calibration on a GPU does not validate novel PIM or chiplets.
A4: Hardware changes may alter numerical behavior; accuracy must be checked before interpreting speed and energy.
A5: A finite search budget and legal component library constrain what a negative result can establish.

## What would count against it

Results count against the proposed discovery when a completed search yields no eligible improvement against the preregistered reference, or when apparent improvements disappear under independent calibration, held-out workloads, communication, energy or cost uncertainty, or RTL and physical validation. A candidate is rejected if it violates any hard constraint or correctness gate. A negative result is publishable with its coverage and limits.

For adoption review, distinguish two propositions. A budgeted discovery claim can predict that a specified search method will produce at least one candidate meeting the frozen constraints under a stated budget. If the experiment completes and yields none, that prediction fails. A claim that no feasible candidate exists in a finite domain needs exhaustive coverage or a valid exclusion bound for the untested candidates. Preserve the evaluated set, coverage and unresolved evaluations when reporting a negative search result.

Evaluate the provisional energy and throughput targets separately from Pareto dominance. For instance, a candidate at exactly 0.9 times reference throughput could satisfy the throughput floor and still trade throughput for energy. A Pareto comparison requires checking each declared objective against its comparable reference and uncertainty rule.

## Candidate comparison rules for author review

Freeze the workload, quality conditions, reference, objective units and directions, measurement boundaries and uncertainty policy. For each hard constraint, record pass, fail or unresolved under the frozen rule. A candidate with an unresolved gate remains unresolved. Compare complete objective vectors only within the registered scope, and retain every failed and incomplete evaluation with its provenance.

Shared calibration and reference measurements can correlate the compared objectives. For example, costs of `s` and `1.1s` under the same positive calibration factor preserve their ordering for every allowed factor. Separate marginal ranges can overlap even when that paired ordering is fixed. Conversely, assuming a common factor without evidence can create false certainty. State the joint uncertainty assumptions or apply conservative simultaneous bounds. Retain the evaluated domain and unresolved comparisons when reporting a nondominated set.

## Non-goals

No claim that GPUs are obsolete, no general physical theory, no assumption of a proprietary ecosystem, no game rendering in MVP, no fixed-model ASIC requirement, no claim of commercial viability from simulation alone, no predetermined win for RL, no dependency on another internal project.
