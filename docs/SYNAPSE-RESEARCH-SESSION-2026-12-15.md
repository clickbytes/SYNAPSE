# December 15 phase scheduling research session

The author delegated synthetic studies, literature review and native record creation for a one-hour block. The lead owned question selection, predictions, source comparison, main calculations and integration. Terra implemented independent computational checks. Luna reviewed proofs, alternative interpretations, physical assumptions and literature. Independently written solutions address shared-code error. Both used the same declared models and therefore share their modeling limitations.

The session started at `737e557` and answered fourteen native questions. Each synthetic study has a preregistration commit that precedes its numerical evidence. T-0001 retains the author's choice of the programme hypothesis and first formal version iteration. Q-0015 prepares a local diagnostic. Its tiny CUDA correctness fixture passed with no timing or trace. [Physical control](SYNAPSE-PHASE-CONTROL.md)

## Research graph

```mermaid
flowchart TD
  F["Q-0005 to Q-0007 · Single capacity, FIFO, priority and overhead"]
  C["Q-0008 · Independent resources and phase complementarity"]
  K["Q-0009 · Coupled shares and extra memory work"]
  T["Q-0010 to Q-0011 · Timing identification and bounded errors"]
  X["Q-0019 · Cross-coupled probes and false rejection"]
  E["Q-0012 · Elastic shared control"]
  A["Q-0013 to Q-0014 · Contention, admission and arbitration"]
  P["Q-0016 · First-token and makespan Pareto tradeoff"]
  J["Q-0017 · Energy can reorder the same work"]
  M["Q-0018 · Heterogeneous requests and burst order"]
  D["Q-0015 · Matched local CUDA overlap and copy controls"]
  H["T-0001 and Q-0001 · First formal choice"]
  R["Q-0002 or Q-0003 · Physical baseline"]
  V["Held-out traces · Compare physical controls before ranking"]
  F --> C
  C --> K
  K --> T --> X
  X -. informs optional rate probes .-> D
  C --> E --> A
  K --> A
  A --> P
  A --> J
  A -. motivates the shared controls .-> D
  C --> M
  H --> R --> V
  P --> V
  J --> V
  M --> V
  D --> V
```

For the full native graph, run `python research.py graph --format mermaid`. Use `python research.py trace Q-0019` to follow the final calibration branch into its claims and evidence. Use `python research.py reproduce` to rebuild saved deterministic outputs and rerun their independent checks.

Arrows show scientific progression and how one result informs another test. Q-0015's basic overlap and copy controls can proceed independently of rate attribution. The author gate applies to selection of the first formal physical baseline.

The history audit checked that each of the fourteen committed protocol blobs still matches its preregistration and is an ancestor of the first results commit. A clean-checkout review found three reproduction digests reflecting stray Windows line endings in the working copy. The manifest now pins the canonical Git bytes for every protocol. Numerical artifacts and registered predictions were unchanged.

## What changed in the comparisons

| Question | Frozen prediction | Result that changed the next step |
| --- | --- | --- |
| [Q-0005](../questions/Q-0005.md), [Q-0006](../questions/Q-0006.md), [Q-0007](../questions/Q-0007.md) | `6fdb97f`, `d9be724`, `5f8e521` | First-token gains under whole-request FIFO do not imply earlier completion. A phase-aware shared baseline changes the comparison. Fragment overhead can advance one first token while delaying final completion. |
| [Q-0008](../questions/Q-0008.md), [Q-0009](../questions/Q-0009.md) | `85a6056`, `661dd36` | A second independent resource makes complementarity possible. Coupled rates and transfer work can erase it. |
| [Q-0010](../questions/Q-0010.md), [Q-0011](../questions/Q-0011.md), [Q-0019](../questions/Q-0019.md) | `bafe8ff`, `0677bd5`, `7bb1135` | Equal timings can hide different work. Bounded error makes some decisions unresolved. A nonorthogonal probe can fit exactly while falsely rejecting a gain. |
| [Q-0012](../questions/Q-0012.md), [Q-0013](../questions/Q-0013.md), [Q-0014](../questions/Q-0014.md) | `402d06a`, `015f9b0`, `c38ab04` | Shared lending realizes the ideal overlap. Adding contention can favor isolation. Allowing local arbitration with explicit setup restores some shared wins. |
| [Q-0016](../questions/Q-0016.md), [Q-0017](../questions/Q-0017.md) | `9e60159`, `86ac870` | A policy can lose on makespan and remain nondominated. Energy and timing require different terms even at the same useful work. |
| [Q-0018](../questions/Q-0018.md) | `1273b1c` | Averaging work before taking resource maxima predicts a false gain in one mix and erases request-order effects on burst completion. |

### Research evidence status

| Status | Result |
| --- | --- |
| GREEN | The exact proofs and independent replays support the conditional claims on the registered deterministic inputs. The CUDA fixture supports its tiny arithmetic and stream setup checks. |
| YELLOW | Local achieved overlap, effective rate cross-effects, arbitration cost, transfer occupancy and model fit remain unresolved. Numerical correctness of the tiny fixture leaves all timing hypotheses open. |
| RED | Under the tested models, serial-only comparisons, equal isolated timing, averaged demand vectors and makespan alone each fail as sufficient evidence for general policy selection. No architecture family is physically refuted. |
| GRAY | Physical energy per token, model-quality-matched throughput, thermal behavior, manufacturing feasibility and device cost have not been tested in this session. |

## Next working blocks

These are priorities relative to the next start. Review after each meaningful result and about every ten minutes. Record any changed direction and retain original frozen protocols.

| Working time | Lead and worker work | Required result to advance |
| --- | --- | --- |
| First hour | The lead chooses the highest-value open path from native `start`, `work` and `handoff`. If T-0001 remains open, refine Q-0015's matched controls and evidence review. One worker verifies event and trace boundaries and one challenges rates, workload identity and admissible inference. | A reproducible candidate using separate clean timing and diagnostic traces, or a specific blocking condition. |
| Second hour | With the chosen physical path and frozen method, run eligible correctness, placement and timing controls within the registered cap. Keep raw samples and distinguish unavailable data and failed controls. The coordinator reviews each result against its intended inference. | Positive or negative evidence with known input, quality, realized overlap or placement, and a defensible timing boundary. |
| Third hour | Compare the simplest adequate analytical model against independent traces and retain errors by workload and policy. Revisit perturbation uncertainty, heterogeneous request ordering and the energy boundary before using any ranking. | A calibrated range with a held-out check, or an explicit unresolved model assumption and a narrower follow-up. |

If Q-0002 is selected first, a CPU footprint result calibrates only that CPU memory boundary. If Q-0003 is selected, first verify matching model and numerical quality under T-0002 and review captured evidence under T-0005. If working conditions invalidate a planned paired comparison, preserve diagnostics and reopen the relevant question.

## Limitations and deferred work

The proofs mostly use homogeneous fluid stages, then add specific departures under frozen boundaries. The heterogeneous counterexample shows why that is inadequate for a general inference workload. Source extracts describe authors' hardware, libraries and metrics. No cross-paper result treats Sarathi-Serve and DistServe as matched controls. DuetServe's isolated resource curves leave joint per-phase rates open. MLCommons provides a system energy boundary, while local GPU telemetry remains a component diagnostic. There is no design promotion or formal version release from this work.
