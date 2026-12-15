# SYNAPSE — continuation brief for the local agent

Read AGENTS.md. Resume the unreleased `version/0.8` branch / draft PR #8, not main. Read the I-0009 records, D-0003 and Q-0048/Q-0049/Q-0050. The author controls release and any change to research scope; do not merge the PR or tag a release. T-0008 binding: no GPU launches, no unbounded hardware workload. Default to CPU-only, pinned to at most six logical CPU indices, one BLAS/OMP thread per process. Do not fetch models or optional tools without approval.

## Mission

Investigate an original programmable AI accelerator for single-user local inference, compared fairly with strong central, GPU and CPU reference architectures. Lower installed interface cost and energy per useful token without giving away accuracy, tail latency, capacity or physical feasibility. Do not optimize the simulated score at the expense of the real goal.

Read [COST](COST.md), [BLOCKED-ATTENTION](BLOCKED-ATTENTION.md), [RESOURCE-FLOOR](RESOURCE-FLOOR.md), [PROJECTION-PIPELINE](PROJECTION-PIPELINE.md), [PACKED-BYPASS](PACKED-BYPASS.md). Reproduce the frozen recurrences/receipts using the commands in [analysis](../analysis/README.md). C-0154–C-0164 are conditional and synthetic; no A2 winner. Prior measured CPU/GPU FP16-KV, 32-step teacher-forced rates are numeric targets, not a matched comparison to the FP32-KV three-step service model. Do not use v0.8 as proof of silicon performance.

## The next discriminating fork

```mermaid
flowchart TD
    W[Packed weights and KV backing] --> C[CC: wide central link]
    W --> N[NN: memory-local engine]
    C --> CE[Equal arithmetic and dataflow]
    N --> NE[Equal arithmetic and dataflow]
    CE --> A[Packed coefficient producer]
    NE --> A
    A --> F[Bounded FIFO or direct operand route]
    F --> M[Ordered MAC and reduction]
    M --> S[Output and scalar control]
    S --> K[Causal grouped attention]
    K --> V[Validated output]
    V --> R[Matched area, energy and latency]
```

Q-0049: build a bounded producer/consumer path that avoids a full decoded row bank, but pay for all coefficient routing and FIFO/register reads/writes. Native direct scalar decoding is checked by C-0164. It does **not** solve parallel reduction dependence or guarantee memory power savings. Make a small exact C++ reference and event simulator; keep the trusted `blocks.hpp` and `packed.cpp` reference frozen. Prefer a legal per-block stream with 16/32/64 lanes and irregular tails before scaling to the hypothetical 2048 lanes. Compare separate MAC/decoder lanes, FIFO depth, valid/ready backpressure, transfer width, dependent accumulation recurrence and explicit issue/commit. Prove hold/release, no missed/duplicated terms, no illegal bank reuse, and account for all stored/transient operands. Compare Q4_K and Q6_K on deterministically generated boundary/finite/signed/subnormal cases. Use bitwise ordered control or a preregistered tolerance with separate exact numerical audit when changing reduction order. Keep the failed results.

Use non-overlapping discovery/train/test cases, freeze protocols before new outputs, archive raw rows, complete references and tests. Exhaustively enumerate small discrete resource spaces before a bandit/RL; invoke RL only when a defined reward, action, transition, costs, test split, and exhaustive or strong classical controls are available. Reward is constrained throughput/area/energy with accuracy, latency and resource constraints rather than invented weights. Actual MAC, unpack, ports, buffers, backing/link and internal costs are separate resources.

### Acceptance gates

1. Correctness: no mismatch in fixed ordered probe and independent scheduler/operation/byte audits. If using a changed summation, apply registered tolerance and fresh numeric checks (not bitwise claims).
2. Service: same traced model and output contract for CC/NN, two buffers, independently tuned known-prompt causal grouping and last/all logits, strong central width control. Full decoded bank and bypass candidates compared with total scratch, producer/consumer stalls and tail drainage. No free local broadcast or decoded movement.
3. Resource: report Pareto (lanes, decoder, backing, external link, local/FIFO ports, workers, internal root transport, scratch). Aim to remove the 32.178 GB/token extra full-array write/read requirement, not merely rename it. All physical byte paths remain charged. Do not claim equal hardware when adding decoder lanes or SRAM ports.
4. Mapping: if tools actually available, map bounded packed operand and FIFO/controller plus reduction blocks against pinned existing cell evidence and run independent checks; no fake clock/area/pJ/B. Yosys/physical synthesis was not available in the connector session. Absence of tools is a blocker for Q-0050, not data. Same measured workload and quality on CPU/GPU later only with author approval under T-0008. Report measured, derived, assumed and speculative separately.

## Checkpoint discipline

Commit registration, tested executable, exact receipts, then claims and report. Use native ResearchGraph IDs, regenerate, validate and test. Preserve previous negative outcomes; no A2, no merge to main, no release without author. If results fail, still archive them. At handoff include the best credible next experiment, material blockers and exact commands. T-0011 records the author decision for physical work.

The H832 examples show near can lower required external link width when internal service is very high; width is not proof of area or board power. At H320/H512, serial service cannot reach historical numerical GPU targets. The optimistic stream uses 2048 MAC and 2048 decoder lanes, 256 full-head FP64 workers, and 8192 B/cycle decoded SRAM per direction. No need to start with that extreme. Start with a low-resource physically understandable engine; optimize only after measured or validated service.
