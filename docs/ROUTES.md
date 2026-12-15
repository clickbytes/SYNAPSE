# Routed projections | four-stage report

[I-0004](../iterations/I-0004.md) registered the comparison in 75d9668. Commit 1028060 locked selection before validation. Keep [Discovery III](DISCOVERY-III.md) as the historical eight-bit reference. All receipts are in [experiments/routes](../experiments/routes).

## 1. Numerical isolation

On Qwen3-4B layer 35, both FP64 decompositions have the same counts against FP32. Every row below uses the same FP32 prefix up to layer 35. Each substitution fixes both the stated value and the earlier reference inputs. The individual branch tests are exploratory after seeing the paired result.

| Last FP32 substitution | Down misses | Final misses |
|---|---:|---:|
| Layer input | 16 | 18 |
| Attention residual | 16 | 17 |
| FFN norm | 16 | 16 |
| Activated gate and up | 2 | 0 |
| Product | 2 | 0 |
| Both final addends | — | 0 |

Fixing only gate after norm leaves 9 final misses. Fixing only up leaves 6. The first failing sampled stage at common residual is down. Sub-threshold upstream differences matter. The replay verifies FP32 gate, up and output bitwise and compares promoted values with absolute and relative tolerances 2e-5. This isolates a sensitivity on four tokens. It does not repair or supersede the 16 end-to-end misses in C-0132.

## 2. Communication and reduction

The last three bits select bus (00), ring (01), binary tree (10) or mesh (11), then central (0) or distributed (1) accumulation. Only columns can combine partial results. The 192 previous designs expand to 1152 legal structures. Projection traffic uses a controller and four or eight owners. Inputs follow outward paths with whole 256-element blocks, larger shards first. Equal-sized results return in reverse depth order. The unidirectional ring numbers return paths by distance to the sink. Mesh routing is row-major with horizontal paths to the first column and a vertical trunk. Four owners leave one idle site in a 2 by 3 rectangle. At four owners the tree and mesh produce equivalent depth loads.

Each round pays latency plus the busiest directed link service. The shared bus serializes traffic and can transmit a multicast once. Distributed bus reduction uses a logical binary tree over that bus. Every combine adds scratch reads and writes, with vector service charged at the busiest receiver per level. Weight and KV service remain unchanged. The model assumes forwarding storage and synchronous rounds. Per-link width is matched, aggregate wire area and power are not. Counts below cover 36 layers for prefill 24 positions on two requests plus two concurrent decode requests with 3071 prior positions.

| Topology | Rows | Columns central | Columns distributed |
|---|---:|---:|---:|
| Bus | 306568764 | 357159312 | 358459992 |
| Ring | 325108836 | 389698380 | 363899952 |
| Tree | 310490280 | 356941296 | 349206408 |
| Mesh | 310490280 | 356941296 | 349206408 |

Simulated cycles for prefixes 11011011 and 11111011. Distribution hurts bus columns and helps the other three. All twelve transfer 17209368576 backing bytes. Rows on a multicast bus win at 1, 2 and 4 cycles per hop and with half projection bandwidth. The locked column regret is 13.91% at baseline and 14.90% at half width.

## 3. Search

Selection uses the four earlier training cases. The only Pareto point is 11011011000 with 620626392 cycles. Each method proposes 64 distinct designs per seed across five seeds before exhaustive comparison. Exact hits were evolution 5, hybrid 4, prefix Monte Carlo 2, random 0 and Q-learning 0. The temporal difference method uses feasible prefix actions, epsilon 0.25, alpha 0.5, discount 1 and one reverse sweep with binary terminal nondominance reward. Masks and observed frontiers change across trials. Host times include shared memoization. Equal proposal counts do not imply equal wall time. These pilots do not establish optimizer superiority.

## 4. Energy audit

At 1 GHz, the 75 W ceiling if all energy goes to backing traffic is 1560.90 pJ/B for prefill or 589.83 for decode on the selected row design. The mutually exclusive MAC ceilings are 118.24 and 258.89 pJ/MAC. For joint bounds each of six event classes receives at most one twelfth of the budget. At least half remains for other expenses. This allocation is illustrative. The audit checks each phase at 15, 25, 50, 75, 150 and 250 W, including the supplementary centralized column cases.

The row tree sends 149/56 times the projection byte-hops of the bus. At equal noncommunication energy, the bus loses its advantage above that ratio of unit prices. The [GPU inventory](../experiments/inventory/host-gpu-energy-counter-2026-12-15.json) records API statuses only. The earlier phase-energy study uses abstract schedules. Neither measures these candidate circuits. No matched silicon energy, calibrated power, cooling conclusion or A2 selection follows. No GPU was used.

## Reproduction

Run in the Discovery III environment from the repository root with one BLAS thread. The first command requires the pinned external GGUF. Compare its parsed output with ablation.json. Removing explore_gate_only and explore_up_only from both modes recovers residual.json.

    python -m simulations.residual_probe --model dist/q.gguf
    python -m unittest simulations.test_residual_probe simulations.test_route_engine simulations.test_route_search
    python -m simulations.route_study
    python -m simulations.route_energy

The study replays all deterministic selection and validation fields except host timers. The energy command verifies energy.json and prints central.json. The original select and validate subcommands create new files exclusively and refuse to overwrite receipts.
