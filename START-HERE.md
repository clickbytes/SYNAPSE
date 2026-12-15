# SYNAPSE — local start

**Scalable Neural Architecture Program for System Exploration**  
Independent AI Hardware Architecture Discovery Laboratory.

This checkout is an initialized research project. Start with the [research brief](build/BRIEF.md), [claims and evidence](claims/README.md) and [open questions](OPEN_QUESTIONS.md). Run `python research.py handoff` for the live queue. The original ResearchGraph example is excluded from SYNAPSE evidence.

## Current work | Adaptive resumption and attention placement

Read the [0.7 report](docs/REJOIN.md), inspect the [offline explorer](dashboard/processor/rejoin.html) and run `python -m simulations.rejoin_replay`. Check the placement, long input and distributed controls using the report. T-0008 remains binding. Q-0048 asks how much dedicated attention hardware can cost before losing its advantage.

## Previous work | Private inference streams

Read the [0.6 report](docs/SHARING.md), inspect [private service](dashboard/processor/sharing.html) and run `python -m simulations.sharing_replay`. T-0008 remains binding. Q-0046 asks whether an adaptive policy can avoid extra weight reads.

## Previous work | All positions and service

Read the [0.5 report](docs/POSITIONS.md), inspect the [offline explorer](dashboard/processor/positions.html) and run `python -m simulations.positions_replay`. T-0008 remains binding. Q-0045 returns to independent request contexts and memory ownership.

## Previous work | Fanout and arithmetic

Open [the offline fanout explorer](dashboard/processor/fanout.html) locally. See [the report and reproduction commands](docs/FANOUT.md) for the numerical gates, bandwidth controls and component energy limits.

## Previous work | Routed projections

Read [the four-stage report](docs/ROUTES.md) for controlled numerical substitutions, 1152 designs, five optimizers and energy thresholds. The interactive explorer below covers the earlier eight-bit space.

## Previous work | Architecture Discovery III

Open the [36-layer explorer](dashboard/processor/layers.html) offline and read the [results and replay instructions](docs/DISCOVERY-III.md). Fixed rows tied the free oracle. FP32 verification failed at the last layer. No A2 was selected.

## Previous work | Architecture Discovery II

Open the [evidence and replay guide](docs/DISCOVERY-EVIDENCE.md) for the latest results, the [architecture explorer](dashboard/processor/discovery.html) for interactive comparisons, or the [Phase II close](docs/PHASE-II-CLOSE.md) for the frozen executable P1 reference. Open the HTML locally from a checkout.

The [seven-family comparison](claims/C-0130.md) covers layer-zero attention and output projection. [Held-out validation](claims/C-0131.md) found a ranking reversal. Neither layout qualifies as A2. [T-0010](tasks/T-0010.md) tracks complete-layer comparisons. Keep [T-0008](tasks/T-0008.md) in force for hardware work.

## First architecture comparison (2026-12-15)

Read the [mission handoff](docs/SYNAPSE-MISSION-STATE.md) before any new measurements. The owner now caps CPU use at eight cores and 75 percent, and GPU utilization at 75 percent. Run offline verification with NumPy using python -m analysis.replay. T-0008 records the missing device limit.

[Decision D-0002](decisions/D-0002.md) adopts the [working hypothesis](HYPOTHESIS.md). The [report](experiments/mission/report.md), [test tables](experiments/mission/comparison.md) and [offline dashboard](dashboard/index.html) distinguish physical measurements from the speculative A1 design. The adverse scenario rejects robust dominance.

## Historical checkpoint through Q-0037 (2026-12-15)

Can separating prefill and decode improve inference under a fixed resource budget? The [hypothesis](docs/SYNAPSE-HYPOTHESIS.md) remains a draft. The evidence so far explains why the answer depends on the comparison and measurement method.

1. **Scheduling models.** In the [linear model](claims/C-0004.md), static separation cannot improve completion over shared FIFO. [Earlier first tokens](claims/C-0005.md) can coexist with later completion. In the [two-resource grid](claims/C-0020.md), workloads with identical isolated timings can have different split outcomes. [Handoff costs](claims/C-0030.md) can reverse a win even at fixed modeled loss. These are conditional model results.
2. **Physical controls.** [Pair timing](claims/C-0065.md) can improve while one operator finishes later. [Power placebo windows](claims/C-0060.md) exceeded the 10 W threshold twice in twelve pairs without a worker. Both fell outside the registered gate. Preserve the controls when interpreting timing or power.
3. **CUDA mechanism.** In the [matched runner](claims/C-0067.md) at eight requested connections, recurrence was faster than serial in all four own-route processes and slower in all four other-route processes in both orders. All eight SGEMM processes were mixed. [Highest stream priority](claims/C-0068.md) met the joint recovery criterion in zero of four blocks per order. These local event timings establish neither an inference speedup nor a hardware mechanism.

The matched runner changed the initial operation and measured operation together. [Q-0038](questions/Q-0038.md) separates them. Its [preregistration](experiments/phase-control/crossed-operator-preregistration.md) tests both explanations across eight cells. Follow the evidence links in each claim to the protocol, data and analysis. Use `python research.py work` for the separate author decisions on formulation and the M01 model, build, budget and verification.

## Quick start (Windows PowerShell or Linux shell)

```sh
git clone --branch version/0.1 https://github.com/clickbytes/SYNAPSE.git
cd SYNAPSE
python synapse.py doctor
python synapse.py smoke
python research.py start
python research.py handoff
python build.py --check
python build.py --test
```

Use Python 3.10+ and Git. On Windows use `py -3` instead of `python` if necessary. No third-party Python packages, CUDA toolkit, model weights, paid API, or internet access are required for the SYNAPSE smoke test. Cloning and optional external software installation do require network access.

Skip initialization on this branch. ResearchGraph provenance is pinned to upstream commit `c5fb7d60469000b1b6222882eacb2380b08612d7` (tree `c87e3462834340c0bc9370d3d9aec818d10bb8f6`).

## Research charter and synthetic checks

Read [project research charter](docs/SYNAPSE-RESEARCH.md), [draft hypothesis](docs/SYNAPSE-HYPOTHESIS.md), [roadmap](docs/SYNAPSE-ROADMAP.md), [benchmark protocol](docs/SYNAPSE-BENCHMARKS.md), and [initial agent prompt](docs/SYNAPSE-AGENT-START.md). Q-0001 was resolved by D-0002. Commit each new preregistration before collecting its measurements. Use the native framework to generate README.md and other reader views; do not hand-edit them.

A mathematical smoke test can also be run explicitly:
```sh
python synapse.py estimate --parameters-b 32 --bits 4 --bandwidth-gbs 256 --utilization 0.7
python -m unittest tests.test_synapse_bootstrap
```
This is a synthetic memory-only upper bound, not a measurement, forecast, or result about a real processor.

## M01 inference benchmark

See [benchmarks/README.md](benchmarks/README.md). Install or build a pinned llama.cpp revision with CPU and CUDA support and obtain a permitted local GGUF model; do not commit weights. Start with a model that fits in both RAM and available VRAM. Register the workload, model checksum, software revision, repetitions, warm-up, quality criteria, CPU/GPU settings, and stopping rules before collecting results. The intended initial workstation is a 16-core CPU, 128 GB RAM, and RTX 3070 Ti; discover the actual CPU, memory, GPU/VRAM, OS and driver rather than assuming them.

Large local data and outputs belong in ignored `dist/synapse/` and `external/`. Commit small reviewed manifests, summaries and checksums, not raw model files or millions of candidates.

## Boundaries

No internal clickbytes project is required. Do not modify the upstream research-boilerplate or publish a research release without explicit author approval. No claim of novelty or superiority is made here. Framework maintenance and upstream contributions are separate choices; preserve the pinned provenance in [docs/SYNAPSE-FRAMEWORK.md](docs/SYNAPSE-FRAMEWORK.md).
