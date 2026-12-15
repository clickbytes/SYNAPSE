# Analysis guide

How a reader reproduces each number. Every calculation the records or the manuscript quote has a row here: the claim, the script, its inputs, the command and what a run verifies. For a new or revised calculation, update its row in the same change.

## Rules for a calculation

- **Every random computation takes an explicit seed**, written in the script and in the iteration's method.
- **A table is written by its script and never typed.** A test regenerates it and compares it with the saved file; where a second implementation can check the result, it checks the newly generated table, not the saved one.
- **A figure that displays data is generated from the data**, not drawn.
- **An input records where it came from**: its source, its version or access date, and a checksum. Inputs that are not committed are listed in [`data/inputs.tsv`](../data/inputs.tsv).
- **A number is quoted with its denominator, its unit and its date.** A number with a time in it names what the time was.
- **Examples and self-tests are labelled as such**, and a missing input is named, not worked around.

## Guide

One table row per calculation, with these columns: the claim, the script, its inputs, the command, and what a run verifies.


## Simulations

A simulation lives in `simulations/<model>/` with a README that states the question it answers, its parameters, the command and the check. Report what the model shows and how sensitive that is to its parameters separately from empirical support: a simulation changes the status of no observation.

| C-0005 | `simulations/phase-split/run.py` | [Frozen deterministic grid](../simulations/phase-split/protocol.md) | `python simulations/phase-split/run.py` followed by `python simulations/phase-split/check_events.py` and `python simulations/phase-split/summarize.py` | Regenerates all paired event times, tests them against an independent tick replay and checks the registered predictions. |
| C-0008 | `simulations/phase-priority/run.py` | [Frozen scheduling grid](../simulations/phase-priority/protocol.md) and deterministic Q-0005 split trace | `python simulations/phase-priority/run.py` followed by `python simulations/phase-priority/check_events.py` and `python simulations/phase-priority/summarize.py` | Matches all event times in an independent tick replay and checks the four predictions. |
| C-0011 | `simulations/phase-overhead/run.py` | [Frozen overhead grid and witness](../simulations/phase-overhead/protocol.md) | `python simulations/phase-overhead/run.py` followed by `python simulations/phase-overhead/check_events.py` and `python simulations/phase-overhead/summarize.py` | Checks each event time, fragment counts, the blocking and burst bounds, the witness, and the zero-overhead overlap. |
| C-0015 | `simulations/phase-two-resource/run.py` | [Frozen resource-demand and allocation grid](../simulations/phase-two-resource/protocol.md) | `python simulations/phase-two-resource/run.py` followed by `python simulations/phase-two-resource/check_events.py` and `python simulations/phase-two-resource/summarize.py` | Checks 810 allocation cases, FIFO burst makespans and the preregistered throughput and control comparisons. |
| C-0018 | `simulations/phase-coupling/run.py` | [Frozen coupling and transfer grid](../simulations/phase-coupling/protocol.md) | `python simulations/phase-coupling/run.py` followed by `python simulations/phase-coupling/check_events.py` and `python simulations/phase-coupling/summarize.py` | Compares 2025 cases with the serial policy and verifies the proposed allocation and minimum interval. |
| C-0020 | `simulations/phase-identification/run.py` | [Frozen rate-probe and work grid](../simulations/phase-identification/protocol.md) | `python simulations/phase-identification/run.py` followed by `python simulations/phase-identification/check_events.py` and `python simulations/phase-identification/summarize.py` | Checks signature collisions, sufficient conditions for distinguishing policies, and unique recovery on 81 cases with stronger probes. |
| C-0025 | `simulations/phase-robustness/run.py` | [Frozen probe-width grid](../simulations/phase-robustness/protocol.md), Q-0009 allocation and Q-0010 probes | `python simulations/phase-robustness/run.py` followed by `python simulations/phase-robustness/check_events.py` and `python simulations/phase-robustness/summarize.py` | Checks extrema and robust labels against exact breakpoints in all 972 cases. |
| C-0027 | `simulations/phase-elastic/run.py` | [Frozen phase lending grid](../simulations/phase-elastic/protocol.md) | `python simulations/phase-elastic/run.py` followed by `python simulations/phase-elastic/check_events.py` and `python simulations/phase-elastic/summarize.py` | Verifies all 2430 cases and the per-request bound against static reservations. |
| C-0030 | `simulations/phase-interference/run.py` | [Frozen contention and handoff grid](../simulations/phase-interference/protocol.md) | `python simulations/phase-interference/run.py` followed by `python simulations/phase-interference/check_events.py` and `python simulations/phase-interference/summarize.py` | Checks 48 policy outcomes and attaining admissions against an independent piecewise optimum. |
| C-0032 | `simulations/phase-arbitration/run.py` | [Frozen arbitration grid](../simulations/phase-arbitration/protocol.md), Q-0013 parameter values | `python simulations/phase-arbitration/run.py` followed by `python simulations/phase-arbitration/check_events.py` and `python simulations/phase-arbitration/summarize.py` | Checks all 336 exact cases and attaining resource order against the four independent replay orders. |
| C-0034 | `simulations/phase-pareto/run.py` | [Frozen deadline and handoff scenarios](../simulations/phase-pareto/protocol.md) | `python simulations/phase-pareto/run.py` followed by `python simulations/phase-pareto/check_events.py` and `python simulations/phase-pareto/summarize.py` | Checks six exact makespan deadlines, attainable second-prefill bounds and dominance outcomes. |
| C-0039 | `simulations/phase-energy/run.py` | [Frozen energy sensitivity grid](../simulations/phase-energy/protocol.md), Q-0013 and Q-0014 controls | `python simulations/phase-energy/run.py` followed by `python simulations/phase-energy/check_events.py` and `python simulations/phase-energy/summarize.py` | Checks all 320 exact cases by independent event and energy accounting. |
| C-0042 | `simulations/phase-heterogeneity/run.py` | [Frozen heterogeneous work and order grid](../simulations/phase-heterogeneity/protocol.md) | `python simulations/phase-heterogeneity/run.py` followed by `python simulations/phase-heterogeneity/check_events.py` and `python simulations/phase-heterogeneity/summarize.py` | Checks 480 fixed-share cases using prefix-suffix maxima, periodic intervals and contrasting burst orders. |
| C-0045 | `simulations/phase-cross-probe/run.py` | [Frozen cross-effect grid](../simulations/phase-cross-probe/protocol.md), Q-0009 allocation | `python simulations/phase-cross-probe/run.py` followed by `python simulations/phase-cross-probe/check_events.py` and `python simulations/phase-cross-probe/summarize.py` | Checks all 2025 observations and the false, well-fitted rejection witness using a separate inverse. |

### Local CUDA measurement replay

Run `python -m benchmarks.replay_cuda_evidence` from the repository root to verify the retained summaries for Q-0027 through Q-0034. The command recomputes all eight summaries from archives and, for Q-0032, from the Q-0020 and Q-0026 trace projections. It compares all fields with the committed summaries. The native `python research.py reproduce` manifest also checks the source, evidence and reference summary digests before running this replay. The code only reads archives and uses temporary storage. It launches no CUDA programs and requires no GPU.

## First architecture comparison

| Record | Script | Input | Command | Check |
| --- | --- | --- | --- | --- |
| C-0070, C-0072, C-0073 | analysis/replay.py | pilot and idle archives, hierarchy and device JSONL | python -m analysis.replay | Both journals and all primitive cells |
| C-0074 | simulations/search.py | TRAIN, SPACE, POLICY, SEEDS | python simulations/search.py ../repeat-search | Compare designs and histories, excluding elapsed optimizer time |
| C-0075, C-0076 | analysis/quality.py | initial.zip and paired.zip | python -m analysis.replay | Binary ledger, token traces, vectors, placement and repetitions |
| C-0077 | simulations/reference.py | fit.json and paired phases | python -m analysis.replay | Shapes, service coefficients, residuals and errors |
| C-0078 | simulations/stress.py and analysis/comparison.py | Frozen genome and summary | python -m simulations.stress then python -m analysis.comparison | Adverse gate, thresholds and tables |

[Evidence and commands](../experiments/mission/README.md) include acquisition, hardware collection, replay and uncertainty. The diagnostic operations export never enters the fit.


C-0079 uses simulations/control.py on controls.zip. The command python -m simulations.control ../controls replays saved forecasts and reports incomplete coverage.

2026-12-15. C-0080 uses the original pair archives. Run python -m analysis.replay then python -m analysis.endpoint_audit to regenerate the endpoint ledger.

## Single-session cost and scaled resource study (v0.8 draft)

| Records | Receipt | Replay from repository root |
| --- | --- | --- |
| C-0154–C-0157 | experiments/cost/summary.json and study.json.gz | python -m simulations.cost_receipts --check |
| C-0158–C-0159 | experiments/cost/blocked-summary.json and blocked.json.gz; blocked-native.json | python -m simulations.blocked_study --check; C++ probe in simulations/blocked_probe.cpp |
| C-0160–C-0161 | experiments/cost/resource-summary.json and resource.json.gz | python -m simulations.resource_floor --check |
| C-0162–C-0163 | experiments/cost/pipeline-summary.json and pipeline.json.gz | python -m simulations.projection_pipeline --check |

See docs/COST.md and linked preregistrations. All commands are deterministic CPU-only shape/event replay; T-0008 remains binding. No new native model timing or GPU launch. Prior FP16-KV CPU/GPU timings are numeric targets, not matched performance observations of these FP32-KV simulations.

C-0164: compile and execute packed_bypass_probe.cpp using the exact command in docs/PACKED-BYPASS.md, compare stdout with experiments/cost/bypass-native.json. This tests scalar synthetic accuracy, not performance or physical traffic.
