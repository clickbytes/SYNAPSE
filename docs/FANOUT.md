# Fanout and arithmetic | I-0005

[Offline explorer](../dashboard/processor/fanout.html) · [Receipts](../experiments/fanout) · [Registration](../iterations/I-0005.md)

The cost of sharing a bus depends on how many receivers can use one transfer. A tree can move several packets together if the controller has enough independent ports. The ranking depends on the bandwidth that is held equal. Changing a sum inside a single projection also has a different effect from changing every feed-forward block in sequence.

## Bandwidth controls | C-0137

The original 11011011 design uses four memory-local owners, shared weights, four contexts, a second weight buffer and multicast. The eight-owner control retains 1024 total lanes. All rows use the same 36-layer geometry. The modeled prefill sends 40 positions for one request at 64 B/cycle. Decode sends one new position for each of three requests with 1535 prior positions at 128 B/cycle. KV entries use four bytes per scalar. Timings exclude embeddings and logits. No host duration is substituted for modeled cycles.

| Owners | Bandwidth matched | Bus, full group | Bus, pairs | Tree in rounds | Pipelined tree |
|---:|---|---:|---:|---:|---:|
| 4 | Per link | 305179524 | 307671084 | 307659996 | 304454088 |
| 4 | Root ports | 305179524 | 307671084 | 315500508 | 309091464 |
| 4 | Total installed | 305179524 | 307671084 | 331181532 | 318366216 |
| 8 | Per link | 312213744 | 319688424 | 317527704 | 311115888 |
| 8 | Root ports | 312213744 | 319688424 | 328212792 | 315394704 |
| 8 | Total installed | 312213744 | 319688424 | 392323320 | 341067600 |

Each tree edge gets the original width, half of it or the original divided by owner count respectively. Two root ports are active. A bus grant takes two cycles before data flows and each output sender acquires a grant. For an input, divide receivers into groups and round the number of transfers up. A tree starts each link once. In pipeline mode a receiving node can forward after its first beat and startup. Gather starts locally at all owners concurrently. A three-beat FIFO per link has same-cycle credits, fixed child priority and independent root drains. Round mode waits at each depth. Storage is reserved against the existing scratch limit. Endpoint writes are already in the base model. The link price threshold excludes clocking and idle time.

The four-owner paired-bus loss to depth rounds at equal link width is exactly 11088 startup cycles. The pipeline saves 3216996 cycles over that bus. At equal root width, the bus needs groups of two at four owners and four at eight owners to beat the pipeline. Against depth rounds it needs one and two respectively. At equal installed width even one suffices. Slowing all bus projection payloads changes both directions while leaving startup, weight and KV buses intact. The crossover is one plus the difference between tree and full bus cycles divided by full bus payload beats.

The first historical test rejected a partial beat at 48 B/cycle. The eight historical controls now isolate both extra sender grants and shard tail padding from the earlier packed transfers. No revised result replaces those archives. Synthetic bytes from SHAKE-256 verify complete delivery across 96 phase totals with a separate packet replay. Equal shapes reuse deterministic packet checks. The simulator resets data pins at every synthetic transfer. Its switching totals do not represent a continuous workload.

## Receiver charging | C-0138

[Protocol](FANOUT-LOADS.md) at 5b3044f. The local typical Nangate library gives 1.14029 fF per DFF_X1 D input and 60.6537 fF maximum load at BUF_X1 Z. At 1.1 V the supply contributes C times voltage squared per rising bit. Loading four pins leaves 56.09254 fF per bit before the output limit. Eight leave 51.53138 fF. These are capacitive margins, not timing guarantees.

Twenty checks use the pinned FP32 normalized input and gated product from layer 35. Each packet starts with zero data. Every bus receiver remains connected between repeated grants, even if its capture is disabled. At 64 B/beat on the product, four simultaneous sinks and a tree each charge 1517.93 pJ. Pairs cost 3034.98 pJ. Equality follows from the same receiver transitions. A narrower tree changes beat ordering. No wire lengths, isolation switches, driver internal energy, forwarding FIFO activity, clocks, output collection or leakage enter these pin-only values. No whole-chip efficiency claim follows.

## Summation | C-0139

On the original four positions, reversing FP32 partial sums changed 6794 of 10240 output values even when the product was fixed. Only two values exceeded tolerance against FP32 in that reverse control. Sequential accumulation of 256 rounded products followed by a wider final sum still left 23 own-product output misses against FP64. A wider last accumulator alone did not resolve the problem.

The [follow-up](FANOUT-CONTROLS.md) at 972268c used a common FP32 residual and normalized input and compared three projections. Three candidates had zero output misses against FP64. Balanced FP32 both within each block and across blocks won the maximum-error tie break. Commit e0785f7 locked selection before opening the second sequence.

| Positions | Method | Misses vs FP64 | Misses vs FP32 |
|---|---|---:|---:|
| 1000, 1001, 1002, 88 | Forward | 22 | 24 |
| Same | Balanced | 0 | 15 |
| 147, 6543, 83, 402 | Forward | 18 | 16 |
| Same | Balanced | 0 | 13 |
| Same | Full FP64 rounded at output | 0 | 12 |

The error gate uses absolute plus relative tolerance of 2e-5 each. A full inner tree reduces mathematical add depth from 255 to 8. This does not specify latency or adder area. The inner64 control uses FP64 within a block and FP32 between blocks. Wider arithmetic and the fully FP64 reference are distinct. These controls cover one feed-forward suffix at a time.

## Full propagation | C-0140

The [propagation check](FANOUT-STACK.md) at 0c87732 returns to the observed four positions. Each FP32 path uses its own attention inputs. Gate, up and down use the selected reduction across all 36 layers. The FP64 comparator uses incremental row execution. At each layer the FP32 reference with predecoded weights matched the original packed-weight reference bitwise on all eight probes of the reference trajectory. Weight decoding is shared.

| Schedule | Layer 36 misses vs FP64 | Layer 36 misses vs FP32 | Last logit misses vs either | Maximum logit gap vs FP64 |
|---|---:|---:|---:|---:|
| Forward | 26 | 23 | 0 | 0.0000090914 |
| Balanced | 6 | 20 | 0 | 0.0000075875 |

Despite fewer layer 36 misses, the maximum absolute hidden-state error against FP64 increased from 0.00667228 to 0.00716056. All six remaining balanced misses occur at the first position.

Reject the strict endpoint prediction on a zero-zero tie. All four trajectories returned top five IDs 11, 198, 271, 25 and 374 in that order. The tied embedding projection follows final RMSNorm and reads only the last position. Hidden checks span all four positions. The archived C++ P1 trace independently passed all 151936 last-position comparisons against the reproduced FP32 head with maximum absolute error 0.0000090599. The hash of that FP32 vector matches the propagation run. This does not establish accuracy on long contexts or at earlier output positions.

Keep A2 open. Next compare all-position logits and the cost of pipelined additions under bounded routing and matched clock constraints. No coupling between arithmetic accuracy and modeled cycles has been established.

## Replay

From the repository root use the [Discovery II environment](DISCOVERY-EVIDENCE.md) with one BLAS thread. Open the dashboard locally. Commands without a model use the archived tensor geometry. The audit regenerates schedules, synthetic packet activity and dashboard content and checks stored hashes and arithmetic. It does not execute the GGUF.

    python -m unittest simulations.test_fanout simulations.test_fanout_control simulations.test_beat_replay simulations.test_summation_probe simulations.test_accumulation simulations.test_pin_load simulations.test_propagation
    python -m simulations.fanout_replay

For full reproduction, provide the original dist/q.gguf, the [pinned cell library](FANOUT-LOADS.md) and the P1 trace matching experiments/phase2/reuse/execution.json. Compare parsed output to the matching files under experiments/fanout. Keep the archived selection.json in place. Validation verifies its digest in the replay audit. The frozen numeric comparison uses exact reference hashes and is sensitive to numerical library and host differences.

| Command after python -m | File |
|---|---|
| simulations.summation_probe | numeric.json |
| simulations.fanout | model.json |
| simulations.fanout_control | control.json |
| simulations.receiver_study --liberty PATH_TO_LIB | receivers.json |
| simulations.accumulation select | selection.json |
| simulations.accumulation validate | validation.json |
| simulations.propagation | stack.json |
| simulations.native_head_control --trace dist/reuse/trace.f32 | native.json |

The lead integrated the study, wrote analytical schedules and propagation, and checked packet replay, pin arithmetic and both numerical paths. Gold implemented precision and Liberty tools and reviewed timing. View implemented beat replay and the initial HTML template, and reviewed numerical controls. The implementations share weight decoding and workload geometry. No GPU was used. Keep T-0008 binding.
