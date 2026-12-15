# Q-0048 scalable resource screen — results

2026-12-15. [Registered protocol](RESOURCE-FLOOR-PROTOCOL.md), [frozen source](https://github.com/clickbytes/SYNAPSE/commit/3e358859205cbeab074658fbf401dc06f25bc2f3), [summary and Pareto vectors](../experiments/cost/resource-summary.json), [raw](../experiments/cost/resource.json.gz).

Exactly **672 distinct resource/recurrence vectors**, eight histories, 5,376 matched CC/NN rows and 10,752 placement schedules (plus the 5,376 NN extra-copy sensitivities). All aggregate payload capacity checks pass; no physical layout test is implied. A resource vector is (projection lanes, backing B/cycle, aggregate local B/cycle, external link B/cycle, attention owners, dependent-add recurrence). Each attention owner has 32 complete head workers. With eight owners this is 256 workers, not 32, and requires separate internal query/partial-state transport. All cases use packed 16-row projection geometry.

## Necessary backing and arithmetic requirements

These are floors for this streamed FP32-KV schedule, not measurements of the previously tested FP16-KV CPU/GPU. Nominal clock = 1 GHz. The stream reads 2,491,326,004 model bytes and executes 4,022,272,000 projection MACs per useful step. Attention needs 20,480 FP64 vector elementary operations per key/layer, excluding scalar work and root merge. Link and backing are kept distinct. At 120 tokens/s:

| Retained H | Minimum backing GB/s | Minimum CC link GB/s | Minimum NN link GB/s | FP64 vector Gop/s | Ideal projection lanes |
|---:|---:|---:|---:|---:|---:|
| 320 | 310.390 | 310.390 | 1.3364 | 28.489 | 483 |
| 512 | 317.185 | 317.185 | 1.3364 | 45.475 | 483 |
| 832 | 328.509 | 328.509 | 1.3364 | 73.787 | 483 |
| 4096 | 444.020 | 444.020 | 1.3364 | 362.565 | 483 |
| 16384 | 878.886 | 878.886 | 1.3364 | 1449.728 | 483 |

The lane floor optimistically ignores unpack, local port bandwidth, reduction and every other operation. Near-memory does not remove backing traffic: at H16384, even 512 B/cycle backing at 1 GHz would cap sustained throughput below 70 tokens/s before arithmetic. The capacity at H16384+3 is 7,330,003,200 bytes; allocation overhead and model runtime layout are excluded.

## Historical numerical reference targets (not a benchmark tie)

Historical observed medians come from [mission comparison](../experiments/mission/comparison.md) (Q4_K_M FP16 KV, 32 fixed-token steps). Current analytical service uses FP32 KV and three steps; comparing numerical *rate targets* does not establish a hardware speedup or quality equivalence.

| H | Prior observed CPU tok/s | Prior observed GPU tok/s | Required backing at GPU rate GB/s | Ideal MAC lanes at GPU rate | Best base CC | Best grid CC | Best grid NN with extra copies |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 6.209 | 118.309 | 306.016 | 476 | 11.126 | 98.699 | 98.062 |
| 512 | 5.032 | 106.270 | 280.893 | 428 | 10.627 | 93.334 | 92.764 |
| 832 | 4.443 | 75.342 | 206.255 | 304 | 9.889 | 85.582 | 85.102 |

All modeled rates in the last three columns use r=1, hypothetical 1 GHz; “base” lanes128/backing64/local128/one owner with best tested link. The base prediction holds at all three targets and both recurrences. The scaled grid meets the slower numerical target at H832 only: for r=1, one CC vector and five NN vectors (even with serialized extra copies). At r=4, one CC and two NN vectors pass there. Neither placement reaches H320 or H512 GPU target anywhere in the registered grid at 1 GHz. Lower historical CPU values are achieved in the modeled service under assumptions; this is not a measured CPU replacement.

## Architecture implication: same rate, very different external and internal traffic

At H832, r=1 with 2048 lanes, backing/local 512 B/cycle and eight owners (256 workers), widening CC to 512 B/cycle gives 85.582 hypothetical tok/s; penalized NN at the *same* vector gives 85.102. NN instead at link 8 B/cycle gives 76.214 tok/s, versus CC 2.910 there. Both use the same backing payload. This suggests an interface trade, **not an equal-area or power advantage**: NN eight-owner scratch reservation 2,612,320 B, CC 2,182,880 B; near must furnish the very high memory-side/local service plus private scalar traffic, paid query/state merge and two copies. A narrow external interface cannot substitute for a fast internal store. At r=4 the H832 numerical target requires at least link 256 in the NN grid; the optimistic dependency assumption is decisive.

A less extreme target 40 tok/s at H832, r=1 gives tested Pareto vectors (lanes/backing/local/link/owners):
- CC: 512/256/512/256/8 and 1024/256/512/256/2.
- Penalized NN: 512/256/512/8/8 and 1024/256/512/8/2.

These are a discrete resource frontier, not a weighted hardware optimum. Keeping a central design with the stronger link is mandatory.

## Long context

At H4096, best CC / penalized NN = 46.330 / 46.189 tok/s (r1). At H16384 = 16.991 / 16.972. At the maximum r1 vector, attention consumes 23.47% of CC modeled cycles at H832, 58.57% at H4096 and 84.81% at H16384. Projection service dominates short context; changing the ordered recurrence and memory reuse is more important at long context. For r=4, best CC falls to 34.872 and 11.471 respectively. These include replication and serial merge, not a cost-free manner of parallelizing a dependent sum.

## Audit

1,344 explicit matrix and 1,344 explicit attention schedules, 36 original decode/component anchors and 8 prior four-owner anchors pass (2,732 checks in all). The frozen commit title counted the first 2,724 only, excluding the eight four-owner anchors. Pairwise work and backing conserved on every row; source hashes and raw digest recorded. `python -m simulations.resource_floor --check` regenerates every row. Raw uncompressed SHA-256 `f3e81a8aa7d93676e003b9fae0faecfd03e892ba15855c739cb68097fa216760`.

Eight-owner scheduling and numerical quality are unverified physically and must not be inferred from earlier four-owner attention-only probe. No A2 selection. A worthwhile next intervention is to bound the separable unpack and MAC pipeline rather than buying still more lanes, with a matching strong central baseline.

Two independent reviewers validated every 5,376 row, all source/raw hashes, event and bandwidth conservation, independent coordinatewise dominance/coverage for all 276 Pareto summaries, and exact target counts. Under the *serialized* projection architecture, cycles × lanes >= 2 × projection MACs, since unpack and MAC each use a lane cycle per coefficient. Thus at 120 tok/s the stronger necessary lane floor for that design alone is 966, not 483; the lower figure deliberately counts MACs only. This motivates investigating a pipelined alternative with additional resources. The internal root-link width is a separate assumed provision, not physically priced in the local port dimension.
