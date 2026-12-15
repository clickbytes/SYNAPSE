# Architecture Discovery III | complete layer screen

## Scope and locked gates

Q-0041. Freeze C-0130 and C-0131. Audit the observed 1152 case only as a regression. No new GPU launches. Read the model pinned by experiments/phase2/packed-smoke.json. Process IDs 1000, 1001, 1002, 88 through 36 layers with private causal KV state. Report prefixes at depths 1, 2, 4 and 36. Require no element outside absolute plus relative tolerance 2e-5 each across Q/K/V, attention, residual, gate, up and layer output between FP64 row and column decompositions. Separately test each against the independent FP32 full-prefix reference at the same thresholds. Preserve misses. No logit or other prompt generalization claim.

For timing, use measured tensor dimensions and encoded bytes, assumed FP32 activations and FP32 or FP16 KV traffic. Serial dependency order, balanced owners except for whole quantization block tails. Sum cycles of complete layers, separately from host execution. Validate aggregate timing against explicit tile replay. Compare useful MACs, backing and fabric bytes and charged cycles. Reject illegal capacity and unsupported precision. No family performance factors. The grid consists of tuples (phase, prior positions, tokens per request, requests, fabric B/cycle, KV bytes per scalar).

- Engineering only: prefill 0/4/1/32/4 and decode 3/1/1/128/4.
- Selection: prefill 0/16/1/32/4 and 0/64/1/128/4, decode 127/1/1/32/4 and 4095/1/4/128/4.
- Validation: prefill 0/32/2/64/4 and decode 511/1/2/64/2.
- Final untouched until policy freeze: prefill 0/48/1/96/4 and decode 2047/1/3/48/4. The histories are modeled, not numerical fixtures.

Use eight binary choices: near KV, near weights, columns, four contexts, shared weights, eight vs four clusters, multicast, double buffering. Sharing requires contexts. Fixed aggregate 1024 lanes. Evaluate the same legal genomes under all optimizers. Compare total cycles, backing bytes and fabric bytes across the four selection workloads. Freeze a 24-unique-evaluation budget per seed (11,23,47). Uniform draws without replacement, mutation from a nondominated observed parent to a legal unseen one-bit neighbor with random restart, tabular Monte Carlo prefix actions masked to unseen completions (epsilon 0.25, undiscounted mean reward one for proposals not dominated by a previous observation), and alternating mutation and learned proposals. Exhaustive scoring follows trials. No directional search prediction.

Compare static S0, phase-specialized S1, request S2, layer S3 and causal feedback S4 on a fixed hardware substrate. Charge decision, synchronization, multiplexing and redistribution of quantized weights. Compare to a free layout oracle separately. Predict at least one costed adaptive policy strictly reduces total final cycles versus the best matched static layout over the same sequence. Reject on tie or loss. No promotion without numerical, energy and physical validation. Use energy break-even bounds only.

### Cost and policy lock

Use 32 MiB aggregate scratch and 8 GiB backing. Four-position tiles, 64-row projection waves, chunks of 128 KV positions. Charge Q4_K and Q6_K per full block with independent owner tails. Baseline 256 backing, 1024 scratch and 16 control bytes per cycle, four cycles startup. One eighth of each cluster is reserved for vector work. Split compute equally if weights and KV are at different sites. Double buffering overlaps backing DMA with memory-local work only. Assume ideal multicast transmission but charge every sink write. Report nonzero costs for command and state. No per-family coefficients.

Select a substrate on training only by minimum total static cycles with lexicographic ties. Compare its two software-selectable ownership modes. Assume independently switchable layers, first placement provisioned at load, persistent thereafter. Charge 64 cycles plus 1 percent service mux penalty per adaptive layer, 128 bytes of configuration per layer, and a barrier, cache invalidation and full backing read/write plus one full link pass of packed matrix bytes per changed layer. S1 selects by phase training totals. S2 uses current link width threshold 64 (columns on narrower links). S3 uses the same threshold for matrices with more input than output features in aggregate and rows otherwise. S4 follows previous observed communication pressure, starting with rows and choosing columns above 50 percent link payload service share. Include a contextual bandit trained on training observations only (phase and link width class, epsilon 0.2, seeds 11, 23, 47, 24 request decisions, negative paid cycles); no future feedback. Compare to a free per-layer oracle, fixed per-phase bound and best static on the locked substrate. Use prefill then decode in listed order. Derive single-resource energy ceilings at a hypothetical 1 GHz, never measured power. Treat the learned scheduler as exploratory. No adaptation result transfers to physical hardware.

## Outcome | I-0003

The registration above predates evaluation (9d145db). The executable policy freeze b84b745 predates opening the final split. Read [C-0132](../claims/C-0132.md) and [C-0133](../claims/C-0133.md). Open [the interactive screen](../dashboard/processor/layers.html) locally.

### What ran

D01 reproduced Discovery II. Of 20 observed cases, 110011 won 11 and 111011 won seven. 101111 and 001011 won once each. Their two leading layouts had worst regrets of 42.85% and 43.89%. Free selection within that pair saved only 5,939 cycles overall.

D02–D04 executed eight-owner FP64 projections with incremental causal state through 36 Qwen3-4B layers. Eight probes across four positions give 5,013,504 comparisons per pair. Row vs column passed. Both full-prefix FP32 comparisons passed through depth 35 but missed 16 of 10,240 output elements at depth 36, all at the first position. No threshold changed. Both executions share decoded weights. This checks mathematical partitions separately from packed block placement. The independent reviewer also implemented the functional path, so implementation independence is partial.

D05–D06 use 192 legal designs from 256 bit strings. In bit order 11011011 means memory-side KV and matrices, rows, four contexts, shared weights, four clusters, multicast and two buffers. It alone lies on the selection frontier. Selection totals 620,648,568 cycles. The following are simulated totals across all requests and layers excluding embeddings and logits.

| Split and phase | Cycles | Backing bytes | Fabric bytes |
|---|---:|---:|---:|
| Validation prefill | 364006224 | 17708285952 | 676233216 |
| Validation decode | 19967508 | 2323537920 | 21417984 |
| Final prefill | 325129464 | 26427949056 | 511819776 |
| Final decode | 36131220 | 3985072128 | 32182272 |

D07–D08 and D11 reject the registered prediction. Both median and worst regret of fixed rows are zero on validation and final. S0 columns take 408,396,744 final cycles. S0 rows and both free oracles tie at 361,260,684. S1, S3, S4 and two RL-B runs stay on rows and pay 364,877,946 cycles. S2 and RL-B seed 47 switch all 36 layers for 430,346,988. Even perfect switching cannot help this pair. Defer more policy training until the bound changes.

D09–D10 are bounded pilots. Exact enumeration followed twelve 24-design trials. Evolution recovered the frontier 3/3 times, hybrid 2/3, random and RL-A 0/3. Three seeds cannot establish optimizer superiority. RL-B learns two actions from phase and bandwidth class with a sample mean. It cannot observe previous layout in its policy state. See search.json for proposal histories and host costs, policy.json for decisions and training time.

D12 gives conditional ceilings. At 1 GHz and 75 W, assigning the entire budget to backing traffic would permit 922.69 pJ/B prefill or 680.00 pJ/B decode. Assigning it to arithmetic alone gives 139.54 or 213.17 pJ/MAC. These mutually exclusive ceilings scale linearly with watts. No board, cost, area, cooling or GPU advantage was measured.

D13–D14 withhold A2. Timing assumes lockstep stages, streaming reductions, vector capacity available at the active site and ideal multicast fanout. SRAM is reserved conservatively per cluster. Scratch overflow rejects a design. The controller serializes requests beyond the active context limit. There is no independent network queue, area price for multicast, migration model or validation of FP16 KV numerics. The detailed replay uses separate DMA and compute clocks with finite buffers but shares wave sizes with the fast path. It exposed a phantom zero-height wave corrected before selection. No universal placement conclusion follows. Next isolate accumulated error with identical inputs at layer 35 and vary reduction and fabric assumptions before widening the search.

### Reproduce from repository root

Use the [Discovery II environment](DISCOVERY-EVIDENCE.md) and one BLAS thread. Keep the archived JSON under experiments/discovery3 unchanged.

    python -m unittest simulations.test_layer_numeric simulations.test_layer_engine simulations.test_layer_search
    python -m simulations.layer_replay
    python -m simulations.layer_numeric --model dist/q.gguf --layers 36 > numeric-replay.json

The first two commands use archived shapes and require no weights. The last requires the pinned external GGUF. Compare parsed JSON to numeric.json on the same numerical stack. Cross-platform floating point maxima may differ. The replay compares all deterministic scheduling outputs and HTML, ignoring host timer differences. To regenerate in a disposable checkout, run simulations.layer_study as a module, redirect simulations.layer_policy to experiments/discovery3/policy.json, then run simulations.layer_view. No GPU is required.

For the follow-up diagnostic run `python -m simulations.layer_diagnostic`. It fixes the final layer input to the FP32 prefix in all three paths. A passing result would narrow the failure to propagation or interactions with preceding layers. This separate diagnostic cannot overturn the original gate.

Engineering follow-up after the locked comparison. [Shared-input replay](../experiments/discovery3/diagnostic.json) still gives 18 output misses at position zero per decomposition, zero residual misses and zero row/column misses. The largest absolute output gap against FP32 falls to about 0.001255 despite more tolerance failures. Previous-layer divergence is unnecessary to reproduce a failure. A passing residual can still propagate sub-threshold differences. Next hold the residual identical and isolate the feed-forward projections and final addition. This exploratory check is separate from the registered 16 misses.
