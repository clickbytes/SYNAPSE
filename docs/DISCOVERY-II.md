# Architecture Discovery II

For a [read-only replay and evidence index](DISCOVERY-EVIDENCE.md), use the archived results at 6d56628. The [interactive view](../dashboard/processor/discovery.html) includes both the selection grid and the separate validation grid.

The owner closed the [P1 campaign](PHASE-II-CLOSE.md) at d8638ba. Preserve A1 and both P1 variants. T-0010 leads. Do not spend another experiment on a P1 component unless the outcome could change the choice among families or resolve a correctness or reproduction issue.

## Milestones

1. Close and synchronize the P1 campaign.
2. Freeze the executable P1 reference, its receipts and limitations.
3. Establish shared workload, genome and separate functional, event and cost models.
4. Execute at least three different organizations, starting with P2, P4 and P6.
5. Check numerical equivalence and account for every modeled resource.
6. Evaluate P1 through P7 at declared fidelity or document rejection.
7. Measure structural search against an exhaustive small space. Use equal budgets, repeated seeds, histories and costs.
8. Compare Pareto frontiers across resource regimes.
9. Validate independently, perturb assumptions and evaluate untouched workloads.
10. Select A2 only on robust evidence or record why none qualifies.
11. Implement the promising components in detail.
12. Compare to compatible physical CPU and GPU evidence, retaining C-0077 through C-0080 and T-0008.

## Mechanisms to falsify

| Family | Data path and organization | Cost and matched rejection test |
|---|---|---|
| P1 | External weights and KV to central programmable execution | Frozen behavior and byte counts anchor the comparison. A common model is a proxy, never a new P1 measurement. |
| P2 | Persistent weight partitions, send activations to owners | Pay backing reads, multicast, result gathering and local arithmetic. Reject a locality benefit if matched communication or latency fails to fall. |
| P3 | Explicit scratchpad shards with local accumulation and peer transfers | Charge fill, replication, bank conflicts and finite links. Reject overflow or slower service than central execution. |
| P4 | Requests with shared immutable weights, private KV, dependency wakeups | Charge descriptors, dispatch, synchronization and private state. Compare conventional scheduling with identical lanes and request count. |
| P5 | Place producers and consumers on separate stages with bounded queues | Charge routing and idle stages. Reject pipeline benefit if throughput fails to improve at matched total lanes. |
| P6 | Broadcast queries to KV owners and return local attention results | Preserve backing reads, charge append, reduction and compute. Test C-0094 beyond payload savings. |
| P7 | Programmable fallback and selected specialized engines | Reserve resources for fallback, code and communication. Reject combinations dominated under matched capacity. |
| P8+ | Compose features beyond the named presets | State the proposed mechanism, baseline, price and rejection rule before comparison. |

## Guardrails

Separate actual numerical execution from modeled resource service and speculative physical cost. Compare compute, bandwidth, capacity, area and cost separately. Keep 25, 50, 75, 150 and 250 W scenarios unavailable until a defensible power model exists. Report per-interface bytes, stalls, utilization and uncertainty. Never infer speed from an architecture label. Begin with component workloads. Reserve separate inputs for validation before selection. Defer RL until simpler optimizers and controls establish a dependable environment. Do not infer model-wide token rates from operator samples.

Use six shared logical processors, single-thread numerical libraries and no GPU under T-0008. Research scope and main publication remain with the owner.

## First registered comparison

Use the frozen layer-zero FP32 attention shapes, one new position including KV append and the Q4_K output projection. Verify all four archived Qwen positions against FP64 central and alternative decompositions with absolute and relative tolerances 2e-5. The event model charges FP32 payloads and synthetic equal-length requests, independently of numerical verification. Hold out context 1152 and batch 2 from selection.

Freeze contexts 4, 256 and 4096, one and four independent requests, half-duplex fabric 32 and 128 B/cycle, eight owners each with 128 MAC lanes, 32 B/cycle backing, 256 B/cycle scratch, 512 KiB scratch and 64 MiB backing. Serialized transfers per interface with four startup cycles. Charge control, movement, quantized unpacking and arithmetic. Exclude host time and uncalibrated power. Compare batch cycles, backing bytes and fabric bytes by Pareto dominance. All families use the same event rules, one outstanding tile per owner per stage. P1 is a central proxy.

Predict P2 reduces link traffic versus P1 at unchanged backing bytes, P4 reduces backing bytes and cycles at four requests versus sequential P1, and P6 reduces cycles at 4096 versus P1 at both link widths and both request counts. Reject each on any missed strict comparison in its scope. Require conservation of useful MACs and distinct link and backing accounts, finite scratch and no overlaps per resource. Keep partial failures. No model-wide or hardware ranking.

Enumerate every combination of memory-side KV and weights, row or column partition, barrier or streaming schedule, single or four contexts and tile reuse where legal. Compare random and evolutionary proposals without replacement at 12 evaluations each on seeds 11, 23 and 47. Score exact Pareto set recall over the summed three objectives across the registered grid, preserving individual scenarios. Track cumulative histories, invalid proposals, evaluation count and elapsed host cost separately. No directional optimizer prediction. Treat optimizer exercise as exploratory.

### Engineering correction after the first named-family pilot

The archived exploratory pilot precedes search. The reviewer found that owner streaming lacked separate stage resources and the hybrid lacked fallback reservations. Lead review also found incomplete hub and partial storage accounting. Preserve pilot results, rerun identical gates and label all revised comparisons post-pilot. Freeze these corrections before the first search. Split lanes equally between streaming stages or distinct compute locations. When both operators are memory-side, reserve 16 of 128 lanes per owner for general fallback and 4096 scratch bytes for resident code. Charge activation gathering, staging and replication reads. Transfer column partials only after projection completes, when stage slots can be reclaimed. Keep the 512 KiB cap and all rejection rules. No other outcome-dependent tuning.

## C-0130 | First comparison

[Offline explorer](../dashboard/processor/discovery.html) · [Genome](../experiments/discovery/genome.json) · [Comparison](../experiments/discovery/comparison.json) · [Search](../experiments/discovery/search.json)

**Functionally verified.** Four successive Qwen3-4B layer-zero prefixes from one sequence, with private KV snapshots. The actual Q4_K output matrix has 2560 rows and 4096 columns. FP64 full causal attention and head shards each differ from the archived online FP32 attention by at most 1.43e-8. FP64 projection decompositions agree within 6.67e-16 after shared GGUF decoding. This does not verify a new quantizer or any full-model candidate.

**Simulated.** One append and attention plus projection per request. Initial state is preloaded backing weights, historical KV and a ready query. Query generation and model loading are excluded. Headers, wire delays and clocks are unavailable. The scheduling engine queues dependency-ready commands per resource, using node order for ties. End times release dependents only after every predecessor finishes. Events serialize on each shared channel. Owner-local admission is bounded by the current head batch and one tile. P4 uses batched independent snapshots with a shared tile, private state and explicit wake, join and retirement commands. Migration is deferred. P5 consumes an owner's completed head batch without the global barrier. Its overlap is across owners only. P7 combines streaming, memory-side work and reuse with reserved fallback capacity. It does not execute a general fallback program.

Each FP32 history step is 8192 B across eight KV heads. One head owner processes 128 positions per chunk, four query heads, 1024 useful MACs and 32 normalization work units per position. One 64-row projection tile pays one unpack work unit per coefficient and one MAC per user per coefficient. Reduction pays one add per contributing value beyond the first. These work units and throughput assumptions are speculative. Row partitioning gathers and replicates the 16 KiB activation. Column partitioning transfers eight 10 KiB partials for reduction. The hub uses owner zero scratch. Each transfer pays startup and rounded service. Control uses a separate 16 B/cycle port with 16-byte instructions and 256-byte context state. Utilization is useful MACs divided by installed lane cycles. Wait sums overlap across units. Logical byte counts by interface must not be added as unique payload. Zero wire cost inside an owner and preinstalled code are assumptions. No physical cost ranking is available.

| Simulated batch cycles | P1 | P2 | P3 | P4 | P5 | P6 | P7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 positions, 1 request, 32 B/cycle | 197061 | 76441 | 192121 | 197096 | 192095 | 200645 | 81982 |
| 4 positions, 4 requests, 128 B/cycle | 258896 | 288384 | 238704 | 99573 | 320260 | 340328 | 157160 |
| 4096 positions, 1 request, 128 B/cycle | 333600 | 343547 | 328539 | 333635 | 351278 | 316683 | 320501 |

**Derived.** The summed frontier uses bit order near KV, near weights, columns, streaming, contexts, reuse. Both designs combine local execution and context reuse without splitting into dedicated streaming stages. Row placement 110011 used 3107479 cycles and 5468160 link bytes. Column placement 111011 used 3111446 cycles and 3502080 link bytes. Both used 427868160 backing bytes. These sums weight each grid cell once, not by a measured consumer distribution. Both optimizers averaged two thirds recall. Host seconds in search.json are measured orchestration costs, excluded from scores.

### Reproduce

Use the closing report environment with single-thread BLAS. The pinned trace is local. Recreate with the online implementation and a fresh receipt path if needed. No weights or probes are published.

~~~text
python -m simulations.packed --full --online --generate 1 --receipt dist/new-online
python -c "from simulations.discovery_numeric import *; print(json.dumps(run(Path('dist/new-online/trace.f32'),Path('dist/q.gguf')),indent=2))"
python -m simulations.discovery_engine
python -m simulations.discovery_search
python -m simulations.discovery_view
python -m unittest simulations.test_discovery_engine simulations.test_discovery_numeric simulations.test_discovery_search
~~~

Compare numerical output to numeric.json. The search command writes stdout. Compare all fields except timing with search.json. The dashboard embeds samples of eight events at dispatch, first weight read and completion. For full traces call simulate with full=True. The engine and view regenerate deterministic files. Use an isolated copy for reproduction. The original pilot remains accessible at a0b71b7.

## Validation registration | frozen shortlist

Lock 110011 and 111011 from c2bed72. No tuning on this set. Evaluate all 36 genomes at 1152 positions, two requests and link widths 32 and 128. Use baseline plus one factor at a time: backing 16/64 B per cycle, local 128/512 B per cycle, fallback 32/64/96 of the installed lanes, startup 1/16 cycles. Hold other resources unchanged. Predict at least one shortlisted genome is Pareto in every scenario. Test the stronger claim that one fixed shortlisted design also has minimum cycles in every scenario. Reject on any counterexample. Compare the four archived layer-zero attention vectors projected through actual Q4_K blocks via two native C++20 owner schedules with FP32 products and accumulation against FP64 NumPy with independent dequantization. Require all output elements within 2e-5 absolute plus 2e-5 relative, one full matrix read per schedule and explicitly counted partial transfers. Report failures without changing tolerances. No A2 promotion without independent numerical, service and physical evidence. Compare available CPU/GPU reference scopes explicitly.

## C-0131 | Validation and decision

**No A2 designation.** The current evidence supports testing the memory-local column reduction and row gathering alternatives on larger graphs. It cannot justify choosing a processor. The [validation receipt](../experiments/discovery/validation.json) contains 720 simulated points. With the default resources at 1152 positions and two requests both designs moved 24788992 backing bytes. Columns moved 233472 link bytes versus 364544 for rows. Columns led by 725 cycles at 32 B/cycle. Rows led by 1575 at 128. Reserving 96 lanes for fallback changed the fastest designs to 101111 and 001011 respectively. The shortlist survived the Pareto gate but failed the single fastest design gate.

**Component implementation.** The [C++ schedules](../simulations/owners.cpp) decode one 256-element block at a time with the P1 decoder and reuse it across four vectors. Each of eight owners handles 320 rows or two adjacent blocks per row. The column version adds partial vectors in owner order. One CPU process emulates owners serially. Against independently decoded FP64 projections, worst absolute errors were 1.375e-6 for rows and 1.751e-7 for columns. These are four real attention snapshots, separate from the synthetic held-out timing geometry. The projection counters describe logical work. They exclude loading the input files, query preparation, final delivery and physical communication.

~~~text
python -m simulations.discovery_validation dist/new-online/trace.f32 dist/q.gguf
python -m unittest simulations.test_discovery_engine simulations.test_discovery_numeric simulations.test_discovery_search simulations.test_discovery_validation
~~~

Compare stdout with validation.json. Reproduce in a separate worktree with local input paths, including the original SHA-pinned model. The checked-in files contain only summaries and schedules.

### Physical reference boundary

The [archived physical test](../experiments/mission/comparison.md) used Qwen3-4B Q4_K_M with FP16 KV, one sequence and 32 teacher-forced steps. At 320 prompt tokens the derived rates from measured durations were 47.983 prefill and 6.209 decode tokens/s on CPU and 1825.855 and 118.309 on GPU. All four fitted models failed held-out p90 error limits (C-0077). The 1152 endpoint discrepancy remains unresolved (C-0080). These are historical figures. No GPU was launched.

Discovery uses FP32 payload sizes for one layer's attention and output projection, starts with existing history, and has no calibrated cycle period. Full-model TTFT, decode rate, watts, area, manufacturing cost and physical speedup are unavailable. Dividing a full-request duration by component cycles would be invalid. A matched operator-level CPU capture and a capped GPU capture under T-0008 are still needed.

### Handoff

M1 through M8 have component-level artifacts. M9 has independent counting and one held-out shape, with broader calibration open. M10 records a negative selection decision. M11 covers two concrete projection schedules only. M12 remains open for compatible physical comparisons. No universal optimizer result, hardware readiness or energy advantage is implied. Next test the two layouts on complete layer data movement, including preceding Q/K/V generation and downstream residual consumers. Preserve this holdout as evaluated and reserve new shapes before future selection.
