# Q-0048 follow-up results — causal reuse and endpoint access

Recorded 2026-12-15. [Registration](BLOCKED-ATTENTION-PROTOCOL.md), [frozen implementation](https://github.com/clickbytes/SYNAPSE/commit/de330ab2297996daefae9bbe2f8fb714ee0def90), [summary](../experiments/cost/blocked-summary.json), [raw](../experiments/cost/blocked.json.gz), [native probe receipt](../experiments/cost/blocked-native.json).

## Fixed causal screen

The preregistered joint gate passes: on 48 fresh shapes, grouping eight known causal queries reduces KV backing reads to 12.671–14.805% of the serial query control, and zero grouped CN-versus-CC pairs reach 5% whole-prefill gain. In fact CN loses in all 48 grouped pairs (median −0.0736%, worst −0.1731%). The matched central grouping improves whole-prefill cycles by median 0.0704%, maximum 11.248%; two of 48 reach 5%. The improvement is often modest because ordered attention arithmetic and projection service remain binding. The reduced backing bytes are not a free reduction in logical arithmetic or dependent recurrence. This is query reuse within a known tile, not speculation about future decode tokens.

The optimized schedule agrees with 3,080 explicit chunk scheduling comparisons and 440 original single-query comparisons. The CPU-only C++20 synthetic FP32 probe (`g++ -std=c++20 -O2 -ffp-contract=off`) compares 950,272 words across 20 length/group cases with zero bit mismatches against per-query online reduction, zero independent materialized-softmax tolerance misses, peak absolute error 2.98e−8; all 507,904 tested prefix words remain bitwise unchanged after future K/V perturbation. Grouping and causal masking are functionally validated for this synthetic probe, not full-model quality or timing. Compiler GCC 14.2.0. Probe receipt reproduced on the same host. Actual FP64 circuit area, power and local banks remain unknown.

## Independently tuned last-logit and all-logits workloads

Same training set prescribed before evaluation; each placement and output boundary gets its own legal rows, tile, reuse and query-group policy. Forty-eight fresh cases per boundary, 96 total.

| Boundary | CN vs CC median | NC vs CC median | NN vs CC median | Any >=5% placement gain |
|---|---:|---:|---:|---:|
| Last logit | −0.0662% | −0.3247% | −0.3815% | 0/48 each |
| All logits | −0.0604% | −0.2896% | −0.3183% | 0/48 each |

All 192 placement configurations per boundary fit and execute in the analytical model; all placement contrasts remain within 105% latency of their central comparator. Central uses group 4 on all cases; NN selects group 2. A smaller tile enables all logits, unlike the earlier failed transfer of the frozen last-only schedule. NC/NN all-logit gains reach at most 3.875%/3.796% at narrow link. Worst NN last-only difference is −1.2265%. No tenable prefill speedup claim for the near path from these rows.

## Fresh decode endpoint penalty

Model 40 fresh histories/link/recurrence shapes, selecting row policy and widened CC on observed TRAIN_H only. Add one or two serialized copies at 64 or 128 B/cycle on near-side matrix/KV packets. This is a conservative sensitivity scenario, not a mapped endpoint or sufficient estimate of all potential service/energy overhead. The 64 B/cycle two-copy case has the highest modeled penalty:

| Placement | Same-link median | >=5% | vs widened CC median | Within 105% of widened |
|---|---:|---:|---:|---:|
| CN | −0.01246% | 6/40 | −22.511% | 13/40 |
| NC | +18.0787% | 27/40 | −0.2817% | 32/40 |
| NN | +18.0318% | 27/40 | −0.2396% | 40/40 |

All 40 NN cases lose to the trained wider central comparator, including with zero added cost. Max NN overhead under two copies/64 is 0.87356%, so near would need total area at most 0.9913401 times that of wider CC to exceed throughput/area everywhere at equal clocks. Across the 40 cases the link-only equal-energy crossover ranges 1.159–7.840 pJ/B at fixed 1 GHz, 25 W equal standing power, zero other incremental costs and equal energy per link byte. Those coefficients are *requirements*, not measured attributes. Wider CC does not need to be physically area/energy equivalent; its cost must be measured.

## Decision

Preserve CC, widened CC and NN; NC is a useful weight-local ablation. Do not select a near-KV-only candidate based on a narrow or single-buffer baseline. Equip the central comparator with causal prefill grouping. Make all-logits a separate output contract, and charge endpoint activity. A physical comparison requires mapped arithmetic, backing and transport resources, calibrated area/energy and matched workload/backend. No A2 promotion or release is implied by these analytical results.

Uncompressed raw SHA-256: `68e203d4605019abaf737311540418b7196312a72d6c1e59b0544d524886a0a6`. Reproduce the analytical receipt with `python -m simulations.blocked_study --check`. T-0008 binding, no GPU use.

Independent raw-row review: exact grouped backing/causal counts, appends, capacity, offsets and link counts on 48 fixed and 96 tuned rows; all 480 endpoint sensitivity records and equal-energy/area formulas independently recomputed. Raw and five source hashes agree. The widened CC is specifically trained against NN, not against each individual placement; CN/NC comparisons to it are controls, not their minimum-width alternatives.

Second independent review checks 1,200 deterministic additional irregular chunk schedules and all 960 archived fixed/tuned variant rows, including 384 all-logits variants. No causal/count/capacity defect found. All-logits means computation and scan, not priced retention or host transport of every vector. No broader numerical equivalence follows.
