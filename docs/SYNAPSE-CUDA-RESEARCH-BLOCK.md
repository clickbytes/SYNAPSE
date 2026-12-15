# Local CUDA research block

The lead coordinated short implementation packets and independent review. GPU measurements ran serially so two collectors would not compete for the device. Formal selection under T-0001 remains with the author. Subsequent launchers use hidden child processes and one local session directory. Commit evidence or a checksummed projection when it changes the research graph.

```mermaid
flowchart TD
  A["Q-0015 · matched timing, traces and copy control"]
  B["Q-0020 · full profiles reveal weak and strong overlap"]
  C["Q-0021 · priming changes the later timing regime"]
  D["Q-0022 · separate kernel, worker route and loading policy"]
  E["Q-0025 · change creation and first wait order"]
  F["Q-0026 · swap scored roles and vary requested connections"]
  G["Q-0028 · validate timing model across held-out shapes"]
  H["Q-0023 · correct upload dependency"]
  I["Q-0024 · host and device boundaries disagree"]
  J["Q-0027 · qualify board counter observations"]
  K["Matched-work energy comparison"]
  A --> B --> C --> D --> E --> F --> G
  A --> H --> I
  I --> J --> K
  F --> K
```

Arrows record results that motivated another experiment. Q-0027 does not borrow quantitative calibration from the copy event benchmark.

| Result | Decision |
| --- | --- |
| The four-process common-event timing median was faster, but one full order was slower. Cold one-pair captures all had zero overlap. | Retain separate scoped observations. Profile the complete matched process. |
| Warmed profile intervals overlapped in both timing regimes. A compute-only primer changed the later timing regime, as did a memory-only primer in the other direction. | Cross primer worker with kernel type and effective loading policy. |
| A profiled 64 MiB validating copy ran during its source upload and failed. | Keep the failed capture. Add an explicit upload completion wait and rerun before interpreting copy times. |
| Corrected copies pass, with stronger device increments at the larger payload and occasional negative paired host deltas. | Compare stop-event wait policies. Preserve host and CUDA event boundaries separately. |
| Primer destination tracks the timing regime across verified LAZY/EAGER flags and creation/initial wait changes. Changing the requested number of connections changes observed overlap. | Test matching of primer and later roles, then held-out workload shapes. No conclusion about physical queue mapping follows. |

Primary control is complete at the local operator measurement boundary. Open branches are board-counter qualification and observed-shape prediction. If the board counter cannot support valid bracketed measurements, retain the capability result, stop scoring energy, and continue the timing calibration. If it can, compare fixed useful work under the observed role configurations before making energy claims. Preserve failed or mixed cohorts as separate observations.
