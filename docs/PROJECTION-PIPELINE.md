# Q-0048 pipelined projection follow-up — conditional opportunity and cost

2026-12-15. [Protocol](PROJECTION-PIPELINE-PROTOCOL.md), [frozen source](https://github.com/clickbytes/SYNAPSE/commit/24f8b2b3e3e5fb09a936233c79aa901cecd6bf8f), [summary](../experiments/cost/pipeline-summary.json), [raw](../experiments/cost/pipeline.json.gz).

**Decision:** ordinary buffering alone does not solve the short-context projection bottleneck. A highly provisioned conditional streaming pipeline crosses the three historical numerical GPU rate targets together at r=1, on both near and central routes. It fails the joint target at r=4. Preserve both routes. This is a more expensive execution service than the original, not silicon performance or an equal-area result.

The previous serialized projection floor is 26,377,005 cycles per three steps at 2048 lanes/512 local: packed bytes/local plus two lane passes. Target 118.309 tok/s at nominal 1 GHz allows at most 25,357,327 cycles. Even free attention cannot close that difference with the original service. The new stage model separates decoder and MAC lanes, timed packing/unpacking/banks, and charged read/write of decoded coefficients.

252 resource/recurrence vectors, seven histories, 1,764 rows with both placements and both port modes (7,056 schedules). Every case is capacity-legal in the abstract reservation. 1,063 explicit precedence recurrence comparisons pass. Extra scratch 1,245,184 B; aggregate 2,967,264 to 3,428,064 B centrally, 3,396,704 to 3,857,504 B near. Additional local decoded byte traffic across every three steps is 96,534,528,000 B, i.e. 32.178 GB per useful token. At 120 tokens/s this entails 3,861.38 GB/s of decoded read+write payload, before other traffic. Decoded read and write service of S up to 8192 B/cycle each are explicitly separate assumptions, not free memory ports. Independent unpack/commit ports, reduction timing, physical routing and safe streamed dependencies must still be mapped.

## Best rates under the registered resource maximum

All modeled at 1 GHz, r=1. NN includes two serialized endpoint copy penalties. Historical measured data are FP16-KV 32-step CPU/GPU; these are FP32-KV three-step numerical rate targets only.

| H | Prior GPU target | Old CC | New serial-port CC | New serial-port NN | New streaming-port CC | New streaming-port NN |
|---:|---:|---:|---:|---:|---:|---:|
| 320 | 118.309 | 98.699 | 99.320 | 98.675 | 123.503 | 122.507 |
| 512 | 106.270 | 93.334 | 93.890 | 93.313 | 115.217 | 114.349 |
| 832 | 75.342 | 85.582 | 86.048 | 85.564 | 103.628 | 102.926 |

The best ordinary serial-port gains are under 0.63% whole-service; no 5% gain anywhere. Most configurations lose: 28/1,764 CC and 112/1,764 NN have positive gain. The conditional within-stage streaming bound improves 56/1,764 CC and 224/1,764 NN; 23 and 92 reach 5%, respectively. Maximum gains 20.084% and 19.954%. It is a small viable corner, not a uniformly helpful intervention. The fastest r=1 vectors always employ 2048 MAC lanes, 2048 independent decoder lanes, 512 backing and aggregate local width, eight owners/256 effective FP64 workers, and 8192 decoded service width. No mapped implementation is implied.

## Fixed resource vector and strong central control

For r=1, serial-port mode reaches none of the joint targets. Stream-port mode meets all three at a fixed CC vector (2048 MAC, backing512, local512, link512, owners8, decoder2048, decoded8192) and at two NN vectors, Pareto-minimum link256 with the same other resources:

| H | CC link512 | NN link256, paid copies |
|---:|---:|---:|
| 320 | 123.503 | 122.181 |
| 512 | 115.217 | 114.065 |
| 832 | 103.628 | 102.696 |

At r=4 there is no joint passing vector even in the optimistic mode. The hypothesis that NN gains no more than 5% at matched link=backing512 holds in all 504 paired mode/history/recurrence/vector contrasts; every such NN variant is slower, not faster. The largest NN penalty there is 0.8134% in stream-port mode. Thus one may investigate external-link cost reduction **only** after proving the independent high-bandwidth decoded pipeline feasible at both placements. No RL needed to identify the enumerated feasible corner.

At fresh H4099 the best stream r1 rates are 51.152 CC and 50.980 NN, at H12293 22.525/22.491. The long-context recurrence and backing demands remain.

Reproduce with `python -m simulations.projection_pipeline --check`. Source and raw hashes match the frozen receipt; uncompressed SHA-256 `45ac92eb4da13a036fc2b05b0056031dda9ba02c2a338653738692fbb7e7d027`. No GPU use, no full-model numerical run, no measured clock, joules or area.

Independent audits validate all 1,764 vectors/mode/location work, backing and endpoint counters, capacities, source/raw hashes, old overlapping base rows, all target counts, Pareto fronts and joint decisions. Packed and decoded bank lifetime dependencies are correct under the model. At nominal 1 GHz, the winning S=8192 means 8.192 TB/s per active direction, 16.384 TB/s simultaneous rated service on independent banks; sustained demand at 118.309 tok/s is 3.807 TB/s combined. At a hypothetical disjoint 1 pJ/B this decoded SRAM movement alone consumes 32.178 mJ/token or 3.807 W at that rate; at 10 pJ/B, 38.07 W, before any backing, FP64, decoder, link or control energy. These are sensitivity multiplications, not measured powers. This strengthens the case for testing a streaming FIFO/bypass implementation with mapped costs rather than immediately increasing architectural resources.

For the two minimum joint vectors, relative to their own unchanged serialized baseline the stream saves exactly 6,104,565 cycles per three steps at each history. At the illustrative 25 W equal standing power and 1 GHz, it buys only 152.614 mJ per three steps, or at most 1.58093 pJ per added decoded byte if *all other* incremental costs are zero. At 1 pJ/B, the new decoded traffic uses roughly 96.535 mJ of that budget. This is a stringent necessary conditional cost test for a new pipeline, not evidence that a specific SRAM achieves it.

Interpretation of the wide-link gate: with equal backing and external width, stage times are identical and NN adds only packet overhead, so failure of a large NN gain is algebraically expected. This gate is a negative control for the implementation, not independent evidence that a physical near-memory circuit cannot win.
