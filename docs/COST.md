# Single-session arithmetic and placement cost | Q-0048

**Interim report** — 2026-12-15. Version 0.8 is open. [Registration](COST-PROTOCOL.md) · [Frozen source](https://github.com/clickbytes/SYNAPSE/commit/6bc3ec05a450ded057580e1dbc4c60343c830b1e) · [Summary](../experiments/cost/summary.json) · [Raw rows](../experiments/cost/study.json.gz).

## Decision at the first checkpoint

Reject the registered median latency prediction for near-KV alone. Continue with weights-local service and a shared arithmetic option under explicit conditional costs. Keep a wider central comparator. Do not select A2. The simulations show why a low-link device might benefit from local projection arithmetic, but the result reverses with a stronger central interface or known-prompt weight reuse. No physical area, clock, joules, thermal or acoustic result.

One active session, three new decode steps after each of nine irregular retained histories, four links and two dependent-add conditions. All histories are synthetic. Each architecture independently selects one legal row geometry on the three previously observed training histories. Central and near-KV use identical row selection. Both matrix and attention placement variants get the same 128 projection lanes, 32 hypothetical FP64 head workers, 64 B/cycle backing, 4 MiB aggregate scratch and 8 GiB nominal backing payload. Every route has double buffering in the primary comparison.

## Registered decode results

Positive gain means fewer modeled cycles relative to CC. Median is over a synthetic uniform grid (72 cases); not a forecast of the workload mix.

| Placement | Median gain | Range | ≥5% gains | Within 105% latency |
|---|---:|---:|---:|---:|
| CN — only KV near | −0.00634% | −0.0229% to +26.764% | 6/72 | 72/72 |
| NC — only matrix near | +6.766% | −0.1718% to +72.562% | 36/72 | 72/72 |
| NN — both near | +6.754% | −0.1947% to +72.841% | 36/72 | 72/72 |
| CN with single attention buffer on both | +5.951% | −0.0228% to +41.329% | 39/72 | 72/72 |

The single-buffer contrast is against single-buffer CC, not double-buffer CC. The primary condition was median at least +5% and no point worse than −5%. It fails the median part. All model and KV backing payloads and logical work counts match across the decode placements. A matrix endpoint can send activations instead of weights; a KV endpoint can send query/result instead of the full retained history. Backing traffic remains.

| External width / recurrence | CN median | NC median | NN median |
|---|---:|---:|---:|
| 8/1 | +10.800% | +53.631% | +64.430% |
| 8/4 | +0.850% | +53.622% | +54.472% |
| 16/1 | −0.0086% | +32.786% | +32.777% |
| 16/4 | −0.0072% | +27.569% | +27.562% |
| 32/1 | −0.0125% | +2.067% | +2.054% |
| 32/4 | −0.0098% | +1.620% | +1.610% |
| 64/1 | −0.0128% | −0.0963% | −0.1091% |
| 64/4 | −0.0100% | −0.0751% | −0.0851% |

At H=3073, width 8 and recurrence one, CC consumes 426.546 M cycles/useful token, CN 380.481, NC 197.786 and NN 151.720. Both-near sends 0.0111 GB over the link versus 3.3985 GB for CC, with identical backing payload of 3.3985 GB per token. These decimal GB values reflect modeled counters, not cache-line or measured board transfers.

**Competing investment.** Central widening on the observed training histories selects width 36/37/38/64 against NN at original widths 8/16/32/64, respectively. All 16 selected width comparisons (two targets and two recurrences across four base widths) meet their training target. The central width is fixed before scoring final. Wider CC beats NN in all 72 final cases by 0.0245–0.4993% relative to the wider reference (median 0.14245%). At equal clock, NN would need at least 0.497% lower total area than wider CC to exceed throughput per area on every case. The physically realizable cost of either interface/endpoint has not been determined. For CN alone against the wider CC, two final cases retain ≥5% gain, while 12 fail the 105% latency allowance.

## Prefill is different

48 fresh known-prompt cases with final-logit-only head. The central and near sides tune rows and token tile separately using the three training prompt lengths. Both may share packed weights across known positions. The common-schedule contrast chooses one legal central configuration constrained to fit all four placements. All training choices use the 128 B/cycle decoded-store limit; the chosen policies use packed reuse.

| Contrast | Median gain | ≥5% |
|---|---:|---:|
| CN vs CC independently tuned | −0.0243% | 1/48 |
| NC vs CC independently tuned | −0.2324% | 0/48 |
| NN vs CC independently tuned | −0.1998% | 1/48 |
| NC vs CC with common schedule | −0.1736% | 0/48 |
| NN vs CC with common schedule | −0.1974% | 1/48 |
| Central tuned vs original 8-row, one-position schedule | +21.683% | 24/48 |

The strongest CN prefill point is P=1031, width 8, recurrence one (+8.185%). Attention still reads history independently for each query. A stronger legal blocked-query central attention schedule could remove much of that traffic. This is an unresolved baseline limitation; the next registration must charge causal reuse and query state at both placements. Near output staging sometimes forces a smaller token tile than central, increasing actual backing reads. For all 48 final shapes and each placement, the selected last-logit-only configuration exceeds scratch when asked for all logits. This is a failure of transfer of that frozen configuration. Smaller tiles can fit; evaluate them under a separately registered all-positions schedule.

## Shared arithmetic, conditional cost

If the projection complex really supports 32 effective FP64 workers, reusing it for attention with 512 cycles per crossing (two crossings per layer) passes the 105% latency test in all 72 cases at either central or near endpoint. The largest slowdown versus its dedicated counterpart is less than 0.044%. It would need up to roughly 0.044% total area saving for equal throughput/area across the grid. The same shared abstraction with 16 effective workers and 64 cycles/crossing passes only 14/72 centrally and 8/72 near. Its worst total area saving requirement is about 45%. Worker counts are conditional capabilities, not mapped circuits. FP32 projection MACs, FP64 ordered sums, exponentiation, division, routing and state ports are not interchangeable without hardware cost.

The energy envelope in the receipt is illustrative at 1 GHz, 25 W equal baseline standing power, 0.1/1/10 pJ/B link energy and zero backing coefficient. It is the maximum added average standing power that the changed link payload and cycle count could pay for if every other incremental cost were zero. Larger real logic/state/port activity or altered clocks can consume that envelope. Use disjoint backing, link, local, decode and standing terms. Packet service assumes both endpoints sustain the link while transfers run; additional host-side read/write and endpoint access activity is not fully included in the existing local counter. Endpoint payload is separately recorded. No full-device energy comparison follows.

## Validation and live status

- 704 exact attention comparisons with the independent event scheduler; 2112 projection recurrence comparisons; 36 prior single-session decode points and three P1 matrix controls. Five focused unit tests pass.
- Independent projection audit cross-checked 544 component combinations against a separate implementation and recomputed geometry, operation counts, traffic and capacity for 576 prefill variants. Independent cost audit checked all 72 decode and 48 prefill cases, work/link conservation and area algebra.
- Raw evidence is compressed losslessly because the connector handles small text/binary objects reliably. Its uncompressed SHA-256 is `d56d0472f370a28646089180a6bbd405e68da97678ab6528834b22a2617625f4`. Reproduce with `python -m simulations.cost_receipts --check` (regenerates complete frozen rows). To obtain a fresh uncompressed result use `python -m simulations.cost_study --out dist/cost-study.json` after creating the directory.
- The connector materialized sources and referenced archives by hash. Three large historical mission ZIPs cannot be downloaded in this session; their paths and blob hashes are present in the unchanged remote tree. Local native record check reports only the six pre-existing-evidence path misses for these three remote objects. Other local checks and generated views pass; the full-checkout CI must run unmodified guards. No historical archive is replaced.
- T-0008 binding. No GPU launches, no GGUF numerical run, no RTL synthesis or new physical timings. Scope remains offline analytical. Current iteration remains open for discriminating follow-ups.

**Follow-up:** [Grouped causal attention and endpoint results](BLOCKED-ATTENTION.md) now resolve the blocked-query and all-logit scheduling limitations within the model. The wider central comparator remains undefeated against NN on both decode grids.

**Resource follow-up:** [rate targets and resource floors](RESOURCE-FLOOR.md) distinguish numerical CPU/GPU rate targets from a matched physical comparison.

**Pipeline follow-up:** [projection streaming service](PROJECTION-PIPELINE.md) exposes the extra decoder, scratch and decoded port resources required to reach all prior numerical GPU rate targets even under the optimistic recurrence.

**Preliminary direct packed control:** [native bypass receipt](PACKED-BYPASS.md) passes bitwise synthetic ordered projection; next validate a paid parallel producer/consumer path.
