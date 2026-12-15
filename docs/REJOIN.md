# Adaptive resumption and attention placement | 0.7

[Offline explorer](../dashboard/processor/rejoin.html) · [Q-0046](../questions/Q-0046.md) · [Previous experiments](SHARING.md) · [Receipts](../experiments/rejoin/)

## Decision

Keep two options. Suspend the background group for interactive service when the interval limits matter. Consider joining the group when reducing model reads or total service time matters. Neither rule dominates. The learned policies did not improve the final qualification count over full suspension. Near-KV placement saved link traffic and failed the registered double-buffer speed criterion. No change to the formulation, A2 nomination or physical performance claim follows.

I-0008 used only CPU resources under T-0008. Host measurements cover training overhead. Schedule results are simulated. Numerical checks use the pinned Qwen3-4B GGUF. Long-history timings are synthetic extensions. Physical clock, energy, area, yield and board behavior remain unavailable.

## Four responses to an arrival | C-0149

Three background streams share weights when an interactive stream I arrives. At the end of each four-layer block the controller can finish the current pass (F), suspend the group for all three I steps (S), return to it after one I step (R), or run I to the saved instruction and finish that token together (J). A pass includes all 36 layers and the head. All runs charge the logit scan. On an intervention the private register files and KV histories remain resident. The [frozen protocol](REJOIN-PROTOCOL.md) specifies dispatch, save, restore, bind and lookup costs. Fixed scripts reserve 3,703,488 bytes. A selectable action table adds 4,096 bytes. Both fit 4 MiB.

**Primary test.** J must read fewer model bytes than S, deliver the first reply earlier than noninterruptible guarded execution and finish the whole group within 105% of that same guarded time. It passed 67 of 96 final cases, above the 24-case threshold. The separate qualification test requires the two time conditions and all three I delays within 105% of isolated priority. Only 14 of those 67 pass both tests. J is slower to the first token than S at every one of the 94 actual interventions. The other two cases have no eligible trigger. Preserve them in the denominator.

| Split | Cases | Triggers | Three-part mechanism | Also qualified |
|---|---:|---:|---:|---:|
| Train | 256 | 242 | 182 | 56 |
| Validation | 64 | 63 | 49 | 16 |
| Final | 96 | 94 | 67 | 14 |

| Fixed script | Qualified | Pareto appearances | Median group regret | Worst group regret |
|---|---:|---:|---:|---:|
| F | 0 | 30 | 1.25% | 17.07% |
| S | 74 | 81 | 1.71% | 49.69% |
| R | 0 | 17 | 1.71% | 24.85% |
| J | 14 | 96 | 0% | 21.67% |

Regret divides group cycles by the lowest group cycles among the four fixed scripts in that final case and subtracts one. Pareto objectives are first reply, group completion and model bytes. Ties remain on the frontier. R achieves the two time conditions in 82 cases but fails the combined qualification in every case. Its early reply can be followed by a long pause. J completes the group sooner than S in 78 cases. Individual receipt entries retain intervals, summed response and counters. The timing model does not resolve scheduling inside a matrix.

### Functional check

The first mixed-age training rendezvous uses 8 external B/cycle, packed sharing and arrival at 17/16 of the first isolated pass. I executes instructions 0 through 84 then joins the other lanes at PC 85. The J and R plans each execute 8,364 lane instructions. All 36 per-plan tensor hashes covering 2,241,024 FP32 words agree with private execution, including the complete logits. Greedy choices and 10,616,832 KV bytes match. J consumes 10,227,063,408 model bytes versus 12,462,135,408 for R. The native interpreter reuses P1 kernels. Only these two new plans received numerical execution. The archived replay also checks PC continuity in all four simulated scripts for each of the 416 cases.

## Policy transfer | C-0150

Freeze [training](../experiments/rejoin/train.json) at 218f5a4 and [validation](../experiments/rejoin/validation.json) at 5b91dcb before scoring the [final split](../experiments/rejoin/test.json) at f49ba3f. The SHA-256 of the fitted policy is `7f51cfe120084e6df20401c63e6af0de6d0f258857e85e65d429f98bab582dd0`. All stages use the same policy. The final widths 12, 24 and 48 B/cycle are exact midpoints of adjacent training widths. Nearest-width ties use the smaller width. This is a deliberately bounded generalization test.

| Qualified plans | Training / 256 | Validation / 64 | Final / 96 |
|---|---:|---:|---:|
| Hindsight bound | 193 | 54 | 78 |
| Single training winner S | 164 | 45 | 74 |
| Static per provision | 193 | 54 | 68 |
| Full-information state table | 193 | 54 | 60 |
| Random actions, median | 135 | 35 | 45 |
| Unseen actions first, median | 165 | 45 | 52 |
| Epsilon-greedy, median | 163 | 46 | 51 |

The static policy is compiled once per provision and uses no runtime lookup. The state table and bandits pay 16 cycles per observed trigger. Hindsight sees all four outcomes without this lookup. Each online policy observes only provision, active background age and completed block. Scores optimize qualifying counts then group time and first reply. The training scripts store no future observation in the policy. There are 145 distinct training states. Only the finite state tables are deployed.

The bounded RL-B experiment is a contextual bandit with one action per triggered episode. At seeds 17, 41, 79, 131 and 211, the terminal qualification counts are 44/47/45/44/47 for uniform sampling, 53/51/49/52/52 for unseen-first, and 51/51/49/48/56 for epsilon-greedy. Median distinct episode-action queries out of 512 are 432, 487 and 480 respectively. Repeated queries do not create fresh evidence. The receipts distinguish these queries from distinct state-action pairs and retain 128/256/512 checkpoints. Median host fit time is approximately 3.38/3.77/5.95 ms respectively on this run. [Fit costs](../experiments/rejoin/training-cost.json) include table construction and omit the shared precomputation of simulated labels. The sample is too small to infer broad RL performance. No RL-A hardware generation was tested here.

## Attention placement | C-0151

The [supplement](REJOIN-KV-PROTOCOL.md) registered at ea4ba24 follows the original final test. It replaces only attention service, keeps the append and introduces synthetic retained histories. Each request contributes three new tokens. H=8192 would require 12,164,495,616 bytes including the 2,497,280,256-byte model. Reject it under 8 GiB. H=4096 fits at 7,332,657,408 bytes. The two-buffer on-chip reservation is 3,835,072 bytes. History construction and full long-prompt numerical inference are excluded.

The explicit event model and fast recurrence match in 828 checks including tails. There are 192 legal service conditions with central 32-worker, nearby 32-worker and nearby 16-worker routes. Query head workers perform ordered dot products and FP64 online updates with assumed service rates. Query distribution, arithmetic recurrence, backing service, result return and finite staging are charged. Physical workers and link drivers have no area calibration. The [C-0094](../claims/C-0094.md) native replay matches all 63 archived payload controls.

| H=4096, 32 B/cycle, recurrence four | Cases with ≥5% reduction | Nearby group cycles vs central |
|---|---:|---:|
| One buffer | 8/8 | 7.018–7.616% fewer |
| Two buffers, primary | 0/8 | 0.00838–0.00922% more |

Both routes read and append 14,506,131,456 KV bytes in total. Central KV link traffic equals this amount. Nearby sends 17,694,720 bytes. With two buffers the first four-position chunk saves 512 transfer cycles per attention call, but the query and response cost 1,048 cycles. Arithmetic hides later transfers. The net 536-cycle loss over 432 calls is exactly 231,552 cycles. This is a latency counterexample despite a large reduction in traffic. Across all widths and recurrences, 144 of 384 matched J/S pairs reduce KV link traffic without shortening the group time. A different placement can also change the admitted groups. Check the model byte counter before attributing a whole-request change solely to KV.

Reducing the nearby engine to 16 workers delivers no group-time win in 144 double-buffer comparisons at H=128, 1024 or 4096. Under central placement, J qualifies in 8 of 48 H=4096 cases versus 48 for S. With 32 nearby workers the counts are 8 and 46. These placements assume different physical locations of an otherwise dedicated attention unit.

## Numerical reach | C-0152

The [long probe](REJOIN-NUMERIC-PROTOCOL.md) at de5ef54 uses actual layer-zero embedding, attention normalization, Q/K/V projections and RoPE. The two synthetic ID arrays match for 997 positions. The periodic stream first repeats ID 1000 at one-based count 998. The other has no repeated ID. Both use a private causal history of up to 4,099 positions. The first four projected positions pass the original absolute plus relative tolerance against the small full-layer reference. Route equality is bitwise. Independent materialized FP64 softmax uses the same FP32 operands.

At counts 1, 4, 997, 998, 1152, 4097, 4098 and 4099 the two routes agree on every FP32 output word. Across 131,072 values counting both routes, there are zero misses at 2e-5 absolute plus 2e-5 relative. Peak absolute difference is 1.0033e-8. Both routes use the same online recurrence. The initial malformed NaN fixture was also short. Repeating with a full-length NaN input and distinct failure messages reproduced every numerical and traffic entry. The result cannot diagnose the CPU/GPU endpoint discrepancy in C-0080.

## Four distributed KV owners | C-0153

The [distributed follow-up](REJOIN-SHARDS.md) was frozen at 65a45a4. Each owner computes a partial maximum, denominator and unnormalized online head sum for its own contiguous range. The first owner rescales each partial to a common maximum and folds in owner order. Only the root divides. This is a separate isolated operator comparison against one nearby owner. The common append is excluded.

| Provision | Speed ratio across 12 long cases | At least 5% fewer cycles |
|---|---:|---:|
| One owner, 32 workers | 1 | Baseline |
| Four owners, 8 workers each | 0.99357–0.99710 | 0/12 |
| Four owners, 32 workers each | 3.00571–3.33509 | 12/12 |

Reject the matched-worker prediction. Holding aggregate backing and KV delivery widths at 64 and 128 B/cycle leaves each owner 16 and 32 B/cycle. Each four-owner execution pays 148,992 internal bytes and six transfer setups plus three merges. The root reuses both drained banks for a 33,280-byte state. The modeled reservation is 4,180,672 bytes, leaving 13,632 bytes. None of the replicated cases reaches the fourfold worker cost. Worker count is only one part of physical cost.

The C++ implementation executes the owners serially and verifies the hashes of both original input arrays. Six position counts on each give 49,152 FP32 words. All pass the independent FP64 criterion. The unique sequence at count 4,099 has one differing output at zero-based index 974, one FP32 step or 2.84217e-14. A second run reproduced all previous entries and recorded the two word patterns. An independent calculation reproduced all 48 cycle totals.

## Energy and physical limits

For a baseline minus an alternative, multiply saved bytes on each disjoint interface by its own energy per byte. Add saved decoded coefficients times energy per coefficient, saved control cycles times incremental control energy and saved total cycles times standing energy per cycle. The alternative saves energy only when this sum exceeds its other incremental energy, including extra logic and changed wire loads. Energy terms must exclude costs already assigned to another term. No measured coefficients are available. See [accounting](../experiments/rejoin/accounting.json).

Across 96 final cases, J versus S saves 174,286,586,880 bytes at backing memory and the same count on the external link, plus 312,281,679,360 local bytes and 219,659,960,320 coefficient decodes. It adds 1,136,065,249,280 decoded-store bytes and 10,240 control cycles. The two external counts describe different interfaces on the same path. Do not price them twice with an end-to-end memory coefficient. Local totals add 7,292,928 scan bytes and, on a switching path, 384 descriptor bytes to the instruction counters. Matrix operand consumption and KV history lengths are identical in the short comparison. Internal arithmetic register activity and policy storage lookups are not separately calibrated.

In the primary two-buffer placement comparison the nearby option breaks even if 14,488,436,736 times link energy per byte covers 231,552 additional cycles of standing cost plus all incremental endpoint costs. Backing traffic does not change. At the assumed normalization of 1 GHz, the most permissive backing-only ceiling in pJ/B is 1000 × watts × simulated cycles / backing bytes. The explorer exposes 15, 25, 50, 75, 150 and 250 W cases. Any other consumption reduces this ceiling. These are necessary limits at a hypothetical frequency. They do not predict board power, cost or cooling.

## Reproduction and review

Run from the root with a single BLAS thread. Use a temporary output directory for fresh JSON. Reproduction of numerical hashes requires the pinned model, compatible CPU arithmetic and libraries. Never overwrite the frozen splits.

| Command after python -m | Purpose |
|---|---|
| simulations.rejoin_replay | Regenerate all three splits, check the supervision digest, native receipts and instruction continuity |
| simulations.rejoin_study train --check | Refit and check all seed histories. Use --times NEW_FILE for separate host timings |
| simulations.rejoin_study validation --check | Verify training digest and rerun validation |
| simulations.rejoin_study test --check | Verify both earlier digests and rerun the final set |
| simulations.rejoin_native | Execute the two C++20 fragment plans against dist/q.gguf |
| simulations.memory_check dist/new-online/trace.f32 | Verify the prior pinned C-0094 controls against experiments/phase2/memory-side.json |
| simulations.rejoin_kv --check | Regenerate buffer and attention placement comparisons |
| simulations.rejoin_long | Execute the long layer-zero controls with g++, NumPy and gguf |
| simulations.rejoin_shards | Reexecute owner reductions. Add --check for archive-only validation of counts, routes, hashes and timing |
| simulations.rejoin_analysis --check | Verify split summaries, energy bounds and numerical counters |
| simulations.rejoin_view --check | Verify the generated standalone explorer |

Run `python -m unittest simulations.test_rejoin simulations.test_rejoin_evidence simulations.test_rejoin_kv_check`. The lead implemented resumption, primary timing, training, numerical and cost checks. Audit independently reconstructed policy tables and checked final gates, hash and stream totals. View reviewed the scheduler, placement and numerical receipts. Gold independently implemented the explicit chunk scheduler. Reviewers shared the frozen protocol and did not rerun model inference. The bounded matched-worker control answers [Q-0047](../questions/Q-0047.md). Continue with [Q-0048](../questions/Q-0048.md) on shared physical resources. Keep A1, P1, R4, R8 and all previous reference experiments intact.
