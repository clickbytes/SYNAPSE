# Phase II engineering packet
Owner delegated offline implementation and review. T-0008 binds all workers. No external sources or DOI claims. Internal specifications below are design choices only.
A owns analysis/periodicity.py and analysis/test_periodicity.py. Use Q-0040 and endpoint_audit.py as internal interface specifications. Generate matched controls and validate records independently.
T owns simulations/events.py and simulations/test_events.py. Implement simulate(rows, **config) returning JSON dict cycles, external_bytes, events (list of dict start,end plus details), and counters. Input list of dict pc, op (uppercase LOAD STORE or arithmetic), dst (register integer or -1), src (list of register integers), bytes (external transfer), work (scalar operations), size (destination bytes). Store reads one register. Model explicit finite resources and dependencies.

## Frozen diagnostic before execution
On 1bcd419 search.predict at 512, compare nominal A1 dimensions across A-J by phase, ignoring feasibility for this coefficient diagnostic. Replace matrix, vector or both with D values independently and perturb D alone by +/-20% (both rates). Predict at least one ordering reversal across these interventions, reject if no strict pair flips. No hardware inference. For engineering smoke tests compare three seeds 17/43/101, eight simulations per optimizer, same functional trace, minimize cycles and lanes jointly. Expect widening can tie under bandwidth pressure. No optimizer superiority test. Verify all synthetic layer intermediate values against float64 NumPy at absolute and relative tolerance 2e-5.

Engineering extensions (design choices). Discovery owns simulations/discovery.py implementing run(rows) returning JSON dict using frozen diagnostic and events.py. Dashboard owns simulations/view.py implementing render(report) returning standalone HTML string. Report keys rows (additional values array), timing (events.py), discovery, physical, error. Only synthetic tests.

## Offline handoff, 2026-12-15

Track B takes priority independently of T-0008. Open [the inspector](dashboard/processor/index.html) locally. Use Python 3.10+, NumPy and g++ with C++20. Run within the shared six logical processors, single-thread BLAS. The following commands assume that inherited affinity and a fresh output directory for regeneration.

    python -m analysis.replay
    python -m analysis.periodicity
    python -m unittest analysis.test_periodicity simulations.test_processor simulations.test_events
    python -m simulations.processor out
    python -m simulations.execute out/layer.asm out/memory.json
    python -m simulations.execute out/layer.bin out/memory.json
    python -m simulations.check_blocks

Only the last command needs gguf==0.19.0. The execute command accepts --config with JSON such as {"lanes":16}. The report preserves host search seconds separately, so regenerated reports need semantic comparison. The stored trace is a seed 17 engineering fixture. Do not overwrite evidence when rerunning.

### ISA 1

One byte 01 followed by four-byte records (opcode, destination, first source, second source). Opcode is the zero-based index in simulations.processor.OPS. Unused bytes are zero. Uppercase mnemonic and decimal indices separated by spaces, one instruction per line. End with HALT. Memory and register indices select entire aligned 64-byte tiles, 256 slots each. JSON initializes successive memory tiles. LOAD reads memory, STORE targets memory, other operands name registers. Reads precede writes. Invalid encodings, undefined reads, invalid quantized codes and nonfinite outputs fail the run. FP32 uses default round-to-nearest with contraction disabled. Transcendentals use host math.

Each tile is row-major 4 by 4. ADD and MUL are elementwise, MATMUL multiplies tiles, SCORE computes half the product with the right operand transposed. SOFTMAX masks above the diagonal. RMSNORM uses unit gain and epsilon 1e-5 per row. ROPE rotates adjacent pairs by row index times 1 and 0.01 radians. SILU is x times sigmoid. KV operations copy tiles without persistence across invocations. DEQUANT maps unpacked codes 0 through 15 to (code minus 8)/8. These occupy FP32 slots. Core --q4k separately decodes packed little-endian 144-byte blocks. It matched 16,384 FP32 bit patterns in 64 synthetic blocks against gguf, including subnormal scales. No packed bandwidth credit.

### What the fixture checks

Batch one, four embedded tokens, width four, one causal head, two residual paths, gated SiLU feed-forward, final norm and four logits per token. All 35 non-HALT outputs including STORE are tolerance checked against NumPy float64 for seeds 17, 43 and 101. Maximum absolute discrepancy on seed 17 was 2.594e-7. Windows text input initially truncated binary code at register 26. Binary stdin and the full layer regression cover this.

Level T uses one eight-lane unit, one DMA, queue eight, issue one, four 16 B/cycle banks sharing 256 KiB and one 32 B/cycle bus with 32 B bursts and 12 cycles latency. The independent review reconciled 73 SRAM tile accesses, ten external transfers and 644 cycles including HALT. The 96 bank wait cycles include conservative advance reservations. WORK counts are explicit proxies, including special functions. No links, caches, spill policy, persistent contexts or validated hardware timing. Doubling lanes alone gave 527 cycles with identical stored output. The fastest of 48 smoke proposals took 362 cycles with two 32-lane units and two DMAs. This costs more resources. No training or optimizer ranking. C-0081 addresses the separate frozen A1 sensitivity diagnostic. These workloads cannot support an A1 or GPU speedup ratio.

Level P illustrates dynamic energy at 1 pJ per work unit, 5 per SRAM byte and 100 per external byte, jointly scaled by 0.5 and 2. At assumed 1 GHz add 10 to 100 mW static component power. These arbitrary scenario bounds exclude board, thermal, PHY, area, packaging and manufacturing. No measured confidence interval.

### Remaining gates

A. Q-0040 controls include a fixed-last reversal, three offset prefixes and two chunk sizes. Offsets do not establish statistical independence. Freeze actual submitted hashes before collection. C-0077 through C-0080 stand. No new calibration or GPU work.
B. T-0009 next checks packed transfers and real GGUF layer outputs. The expected ../q.gguf location was absent at the repository root. Add incremental decode with persistent KV and match each prefix against full prefill.
C. Validate timing on disjoint traces before RL, compare legal placements and scheduling ablations. The search varies only six dimensions.
D. Establish sourced cost ranges and reproduce a component case before estimating area, thermal limits or cost. No A2 nomination, FPGA or RTL promotion.

The lead integrated and tested the components. The endpoint worker independently checked baseline timing totals and rank reversals. The timing worker also wrote search, and the dashboard worker checked script syntax. Browser rendering and full scientific validation remain open.

## T-0009 packed layer engineering packet
Local dist/q.gguf matches benchmarks.paired.SHA. GGUFReader metadata (direct inspection) gives Qwen3 width 2560, FFN 9728, 32 query and 8 KV heads of width 128, RoPE base 1000000, RMS epsilon 1e-6, F32 scales and Q4_K/Q6_K matrices. Independent executor owns simulations/golden.py only. Implement reference(tensors, x, layer=0) using NumPy and gguf 0.19 dequantize in chunks. tensors maps full names to GGUFReader tensor objects, x is [tokens,2560]. Return dict of arrays q,k,v (post norm and split-half rope, flattened heads), attention (prior to projection), residual, gate (after SiLU), up, output. Use FP32 full causal attention without cache rounding. Only engineering conformance tests. Lead owns C++ processor, integration and tests. No record IDs needed.

### P1 functional conformance checkpoint

Correction to the previous handoff. The actual model was present under dist/q.gguf. No download is needed on this machine. Use gguf 0.19.0 with NumPy and g++ as above. The working installation used a temporary PYTHONPATH. Verify the SHA before loading. Run from the repository root.

    python -m unittest simulations.test_packed simulations.test_processor simulations.test_events
    python -m simulations.check_blocks
    python -m simulations.packed --full --generate 1

P1 is a separate descriptor-based experimental ISA for this model. Byte 0 is ASCII P, byte 1 is version 1. Each instruction encodes opcode (OPS index), destination, two sources and a little-endian uint16 tensor or cache index. Tensor descriptors follow GGUFReader order. The compiler emits 697 instructions per full token including eight layer-zero probes, final logits and HALT. EMBED reads one selected row. MATVEC decodes packed rows, uses double dot products and stores FP32. NORM applies learned gain. KV_WRITE appends FP32 keys and values. ATTENTION reads all positions through the current one. Cache lives across tokens in the same process. Feedback uses the previous first maximum, with no sampling or stop-token handling. This is a fixed Qwen3 lowering with variable vector sizes. It does not share the ISA 1 timing path or A1 precision assumptions.

The saved engineering receipt experiments/phase2/packed-smoke.json covers input IDs 1000, 1001, 1002 followed by greedy ID 88. It compares all 151936 logits per position against an independently implemented vectorized causal FP32 NumPy prefill on the same weights and sequence. All four top IDs matched, including next ID 11. Apply the existing logit gates from benchmarks/paired.py plus argmax agreement. The eight intermediate probes use absolute and relative tolerances 2e-5, so the K absolute peak alone can exceed 2e-5. Independent decoder tests compare 64 blocks of each packed type bitwise. The oracle author reviewed the interpreter and identified the quadratic memory risk. Limit this validation CLI to 128 positions. No long-context, tokenizer, llama.cpp equivalence, hardware speed, energy or calibrated timing claim follows. The C++ interpreter and NumPy share GGUF metadata and the model assumptions.

Next connect P1 to explicit tiled memory events with packed byte counts, SRAM admission checks and KV reads. Test these totals against the functional stream before any optimizer gets a reward.

### P1 timing verification packet, T-0009

Use the 079c9f2 P1 smoke workload (IDs 1000, 1001, 1002, one feedback step). Reject a mapping if weight reads differ from actual descriptor reads, KV payload differs from the FP32 cache footprint, a tile cannot fit or outputs differ from the conformance gate. Compare one and two dedicated packed tile buffers on the same 4 MiB SRAM budget with 16 rows per tile, 32 B/cycle external service, 12 cycles startup per tile, 128 B/cycle per local bank, 128 packed elements decoded and 128 MACs per cycle. Predict strictly fewer modeled cycles with two buffers at unchanged payload, reject on any tie or reversal. This is a pipeline sanity check, with no silicon or calibration inference. Lead owns interpreter instrumentation and replay. Independent read-only review checks totals and scheduling.

### Reproducing C-0082

With the P1 dependencies above, use a fresh directory name. The local model stays outside Git.

    python -m simulations.packed --full --generate 1 --receipt dist/new-p1
    python -m simulations.p1_timing dist/new-p1
    python -m unittest simulations.test_p1_timing simulations.test_packed
    python -m simulations.p1_view

The last command rebuilds the dashboard from the archived experiments/phase2/p1 receipt. Compare decompressed JSON, not gzip headers. Stream columns are position, token, PC, opcode, destination, sources A/B, descriptor, actual model bytes read, output elements and logical KV bytes. Events contain position, PC, operation, start and exclusive end cycles relative to this position, weight, KV and local byte counts. Single-buffer events precede double-buffer events. Probe output and host traffic are excluded. Both mappings use the same validated functional outputs. The hardware does not execute them twice.

Each instruction costs one issue cycle. Blocking weight DMA feeds a tile bank. Packed reads, decode, MAC and output writeback are serial within a tile. With two separate banks the next DMA may overlap that service. One input latch broadcasts the activation. Static vector slots, latch, tile slots and KV staging must fit. KV is externally resident with a logical read per position and layer, shared by four grouped queries. Vector functions use scalar work proxies, with no calibrated clock or special-function latency. No host duration is promoted to simulated time. C-0082 records this bounded diagnostic. Next vary shared bank ports and early slot release under equal capacity before optimizing any configuration.

### P1 buffer ablation registration

Use aafeae7 C-0082 receipts and hardware unchanged. Cross one or two slots, separate or shared packed bank ports and release after writeback or immediately after the packed read. Charge every mapping one additional packed compute latch at the maximum tile payload, within 4 MiB. Keep the vector bank independent. In shared mode DMA including startup waits for the preceding packed read to finish, with no bypass. The latch remains occupied through compute. Freeze instruction order, sequential token execution and logical traffic. Reject any mapping with capacity overflow, tile conflicts or baseline mismatch. Predict two slots still strictly reduce cycles per position with shared ports and late release, but tie one slot with shared ports and early release (reject either prediction on any exception). Compare total cycles and reserved bytes, no measured performance claim. Lead implements and tests, independent reviewer recomputes from archived receipts.

### P1 port results

C-0083 narrows the interpretation of C-0082. Shared access with early release ties at both slot counts, so the second slot consumes 127,680 additional bytes without saving cycles there. Keep release and port sharing as distinct search dimensions. The archived results were produced with explicit tile scheduling. The fast replay uses first-tile cost plus repeated initiation intervals for uniform rows and falls back to events for tails. Tests cover port and slot exclusion. The independent reviewer used closed-form matrix periods with unchanged non-matrix costs. Run python -m simulations.p1_ports and compare the parsed output to experiments/phase2/p1/ports.json.

### P1 bounded search registration

Use the C-0083 checked four-position stream and fixed rates. Cross 1/2 slots, release policies, shared/separate ports and 4, 8, 16, 32, 64, 128, 256 rows. Count one physical packed port for single-slot or shared, two otherwise. Minimize total cycles, reserved bytes and packed ports jointly. Reject SRAM overflow above 4 MiB. Exhaust all 56 genotypes as a separate oracle. Compare uniform random draws to uniform draws for four steps then uniform Pareto-parent single-field mutation, 16 evaluations each per seed 17, 43 and 101. Charge duplicates and invalids. Measure distinct global frontier objective triples found and best cycles. Predict at least one missed global point per run, reject if any run covers all points. Report time separately, no training or optimizer superiority inference. Verify one representative per global triple by explicit tile replay. Reviewer checks dominance independently.

### P1 bounded search outcome

C-0084 records incomplete coverage by both methods. Run python -m simulations.p1_search to reproduce search.json on stdout. Search seconds exclude GGUF checks, the exhaustive oracle and subsequent tile replay, which are separate costs. All 96 proposals were evaluated, including invalids and duplicates. The seven frontier representatives passed explicit replay, which uses the same service assumptions. Independent review covered the JSON counts and dominance only. The offline P1 inspector shows controls, frontier and trial histories. No A2 selection. Test reuse of packed weights across multiple prefilling tokens next, keeping decode separate.

### P1 packed row reuse registration

Against 00d86d9 on the pinned Qwen GGUF, execute 1000,1001,1002 then one greedy feedback step. Compare serialized P1 with a lockstep prompt group of three and an isolated feedback step. Read and unpack one matrix row once per group, keep gains and embeddings per position. Check every probe and all logits bitwise against serial execution plus the existing P1 conformance receipt. Predict more than 60 percent fewer prompt model payload bytes, unchanged feedback payload and identical causal outputs. Reject on any mismatch or if static vector slots across the group, one packed and decoded row, gains, KV staging and attention scores exceed 4 MiB. Trace exports and host bookkeeping are outside the modeled device. Preserve raw counters. Lead owns execution, reviewer checks traffic and causal isolation independently. No speed or DRAM controller claim.

### C-0085 reproduction

Use fresh output paths. The original serial comparator was the 00d86d9 interpreter. Group size one now exercises the serial schedule in the same binary. Reproduce in the same compiler and NumPy environment for exact archived comparisons.

    python -m simulations.packed --full --generate 1 --receipt dist/new-serial
    python -m simulations.packed --full --generate 1 --group 3 --receipt dist/new-group
    python -m simulations.p1_reuse dist/new-group dist/new-serial/trace.f32

The grouped stream is instruction-major inside each prompt group. MATVEC charges its entire read to the first lane. Other lanes use the same decoded row. Each attention query reads keys and values only through its own position. Negative feedback sentinels form singleton groups. The archived summary arrays are prompt and feedback bytes, respectively. Reserve three static vector files, a packed and decoded row, one scale vector, external KV staging and one FP64 score vector per serial head. Probe dumps and host temporaries are instrumentation. The CLI writes raw outputs only into the requested local receipt directory. Repository evidence stores their SHA256. The P1 timing explorer still describes serialized execution. Grouped timing needs explicit activation reuse, compute and transfer service before ranking.

### P1 group timing and KV registration

Use 7494813 C-0085 streams. Cross sequential versus three prompt lanes and external versus resident FP32 KV for all four positions. Preserve C-0082 two independent packed banks, 16-row tiles, all service rates and serial instruction costs. Require exact C-0082 baseline. One issue per lane, one vector latch per lane sized to the largest MATVEC input, loaded once per projection. Per tile serialize packed bank read, decode, MACs for all lanes and combined result write. Two DMA buffers, late release, no overlap between instructions. Count input and result vector bank bytes and packed staging writes and reads. Charge static vector slots per lane, latches, two tiles, one packed compute latch, one decoded row, gains, score scratch and KV staging even with residency, within 4 MiB. Resident KV holds the full history without writeback through this request. Charge a serialized local copy on append (read and write at 128 B/cycle), remove external reads and staging writes, preserve attention arithmetic. Reject any capacity, traffic, MAC, feedback isolation or baseline mismatch. Predict fewer prompt cycles with sharing under both policies and less than 0.1 percent external payload reduction from resident KV in the single feedback step. Reject either on any contrary case. Independent reviewer checks schedule and totals. No extrapolation to long contexts.

### C-0086 request accounting

Run python -m simulations.p1_groups and python -m unittest simulations.test_p1_groups. The replay reconciles C-0085 reads, charges every lane its arithmetic and uses C-0082 nonmatrix events. The biggest actual matrix input replaces the previous largest-output latch bound. The independent reviewer confirmed cycle and capacity arithmetic. A single feedback step is dominated by weights. Test sharing across independent requests with private histories next.

### P1 context isolation registration

Run two independent requests on the C-0085 model with single-token prompts 1000 and 1001 and one greedy feedback step each. Compare separate runs to lockstep two-context execution with private position, prediction and FP32 KV state per context and shared packed MATVEC reads. Require identical binary probes and logits per context, actual feedback IDs from its own prior argmax, and identical per-context KV payload. Reject on any mismatch. Predict at least 45 percent lower aggregate model payload during feedback than separate runs, under 4 MiB modeled local capacity with external KV and the C-0086 latch assumptions. Report synchronized service cycles separately from request latency including queueing, which remains unavailable. Lead implements and tests, independent review checks routing and bytes.

### C-0087 independent decode

Run python -m simulations.p1_contexts dist/new-pair --collect once in a fresh directory, then omit --collect for local re-audit. The program accepts time-major interleaved requests with private positions, predictions and layer caches. Each negative sentinel consumes only that request's previous argmax. Stream column one is the flat time-major index, with context given by remainder and position by quotient. All contexts execute equal numbers of steps. Serialized comparison uses the same service model for two position-one steps. The archived gzip counters and per-request hashes exclude model weights. A synthetic test also perturbs only the other request's history. The dashboard compares first and joint completion. The next question is whether sharing helps when requests become ready at different times.

### P1 online dispatch registration

Reuse e06dac9 C-0087 simulated costs S (one) and B (pair) for independent already-prefilled, position-one requests. Compare FIFO singles, immediate ready pairs and a bounded wait of floor((3S-2B)/2) cycles from the oldest arrival. One nonpreemptive engine, FIFO ties by request index, capacity two per dispatch, no dispatch overhead in the primary model. Count arrivals on a deadline as eligible. Freeze two-request gaps at 0, 1, W-1, W, W+1, 2S-B-1, 2S-B, 2S-B+1, S and 2S where W is that bound. Also replay eight-request streams at multiples of S/8 with offsets [0,0,1,1,2,2,3,3], [0,2,8,10,16,18,24,26], [0,16,32,48,64,80,96,112], truncating each absolute arrival. Compare sum of response cycles, maximum, first and last finish, waiting cycles and model bytes. Enumerate offline FIFO partitions for the minimum sum and makespan separately. Predict waiting strictly improves sum over immediate pairing for at least one stream and worsens it on another. Reject if either sign absent. Check sensitivity to one extra S/16 floored per dispatch under the same policies. Lead implements. Independent reviewer checks formulas and extreme cases. This tests scheduling on a trace, not hardware thread superiority.

### C-0088 online scheduling

Run python -m simulations.dispatch and python -m unittest simulations.test_dispatch. Step a Scheduler at each arrival or requested wakeup, submitting simultaneous arrivals together before dispatch. Ready means the first feedback token is available. The archive reports simulated cycles from readiness, excludes prefill, and uses model payload only for bytes. The offline FIFO reference enumerates all partitions, minimizing each objective separately. The P1 inspector shows 26 scenarios. Fixed waiting missed all three longer traces as a strategy for reducing summed response. The next mechanism to test is joining at a layer boundary while preserving private program counters and respecting dependencies.

### P1 layer rendezvous registration

Use 128bb1a C-0088 ten two-request gaps and zero dispatch overhead. For two position-one requests, start immediately. If both ready at zero use C-0087 lockstep. For 0 < gap <= end of layer 36, pause A at the first completed layer boundary at or after B becomes ready, execute B alone through the same layer, then pair the remaining suffix including the output projection. Otherwise finish A then serve B. Charge two switch penalties per join, each zero or floor(S/100), preserving both contexts locally within C-0087 capacity. Serial prefixes use C-0082 instruction times. Shared MATVEC uses C-0087 service. All other instructions serialize. Reject on incorrect boundary, data dependence, missing work or inconsistent endpoint costs. Compare first, last, summed response and model bytes against ready and bounded policies at zero dispatch overhead. Predict at least one positive gap improves summed response over ready but none improves first finish. Reject each separately. Require a second implementation check of suffix costs. Scope is modeled scheduling only.

### C-0089 boundary model

Run python -m simulations.rendezvous and python -m unittest simulations.test_rendezvous. The two prefixes are serialized through the same feed-forward residual. Pair cost minus the shared prefix gives suffix service. The extra layer-zero output probe stays in the prefix. All 36 boundaries have edge tests. The independent reviewer reproduced zero-switch totals from archived events. A separate functional test must still verify private registers and KV continuity at split points.

### P1 split execution engineering check

Run python -m simulations.p1_split dist/new-split7 --collect in the P1 environment. The interpreter runs the prompt in lockstep, pauses feedback context A after the seventh feed-forward residual, executes B through the same instruction, then resumes both at PC 142. Each register file, probe buffer, KV state and prediction remains private. The archived split7 counters match both prefixes and the entire common suffix. Reassembled FP32 probe and logit hashes match both C-0087 isolated requests. Feedback model reads were 2,924,988,008 bytes. This checks one split functionally. It does not measure hardware switching time or validate all boundaries. The scheduler uses modeled arrival times, not host timestamps.

### P1 compositional screening registration

At 24c11d7 cross C-0083 slot count (one or two), port sharing and early release, tile rows 4, 8, 16, 32, 64, contexts 1, 2, 3 and external versus resident KV. One context uses serialized service. Two or three can pair simultaneous independent feedback steps. Only three may share all three prompt positions (no partial group in this screen). Reuse C-0086 rates and allocation with packed slots plus one compute latch and one input latch per context. Use the same hardware for two nonoverlapping workloads, the C-0085 three-position prompt plus one feedback and the C-0087 simultaneous pair at position one. Both use four positions of peak history. No double-counting between workloads. Reject above 4 MiB. Minimize request cycles, pair first completion, pair last completion, combined external bytes, allocated bytes and physical packed ports. Preserve all ties. Compare each workload minimum separately. Predict no legal point achieves all three timing minima and at least one resident three-context mapping survives Pareto filtering. Reject each on contrary enumeration. Require exact C-0086 and C-0087 controls at the original settings and explicit tile replay of every distinct frontier representative. Independent review checks capacity and nondominance from archived values. No area or speed claim.

### C-0090 composition result

Run python -m simulations.composition and python -m unittest simulations.test_composition. The screen caches equal matrix shapes and service configurations, and replays explicit tiles for frontier verification. Inputs are independent requests as defined above. No cross-request state persists between workloads. The forced policy confounds available hardware contexts with active group width. Separate those choices before interpreting the frontier as architecture selection.

Independent JSON review confirmed 66 frontier designs, 33 distinct tuples, all capacities, ports, payload and timing minima. Explicit event replay was performed by the lead only.

### P1 programmable allocation registration

At 7ae7383 keep all 224 legal C-0090 provisions. Treat rows as installed maximum, allow each phase to select any registered smaller or equal tile, serial or grouped prefill if supported, and serial or simultaneous feedback if supported. Hold allocation, ports, release and KV placement fixed. Separate service profiles: minimize total three-token request plus feedback, minimize first completion of the independent pair, or minimize last completion of that pair. For the request only, charge zero then 100000 cycles when changing tile size from prefill to feedback. No changes inside a phase. Break ties by lower last completion then smaller active rows then narrower group. Compare the three profile minima with the fixed grid and check which provisions reach all three in separate invocations. Predict at least one such provision with zero switch penalty and at least one strict request improvement compared with the fixed minimum. Reject separately if absent. Do not equate separate profiles with simultaneous minima. Independent review checks the envelope and capacity.

### C-0091 programmable profiles

Run python -m simulations.profiles and python -m unittest simulations.test_profiles. Indices address the archived C-0090 grid in enumeration order. Prompt policy stores prefill rows, feedback rows and prompt width. Each pair policy stores first and last cycles, rows and active width. The inspector compares separate service profiles. Independent review reproduced all 448 records. The two common provisions remain exploratory. They reserve 95.7 percent of local capacity even at four positions. Investigate admission and spill costs over longer histories before any nomination.

### P1 streaming attention registration

Start at 477c189. Preserve C-0091 designs 137 and 167, 4 MiB, 36 layers, 8 KV heads of width 128, FP32 keys and values. Compare legacy per-layer full staging plus one FP64 score vector against online attention with four positions staged and 32 heads each storing 128 FP64 accumulators, maximum and denominator. Count legacy C-0086 fixed bytes excluding staging, scores and history. Pin as many whole model positions as fit after streaming scratch. Retain the earliest positions, write only overflow to external memory and read every external position per attention step. Cold admission, no teardown writeback. Test lengths 1,4,5,128,512,1152,4096,8192,32768,40960. Predict four whole positions fit but five do not, and at 4096 less than one percent of last-step KV payload is avoided versus all external. Reject independently. Compare C++ online and original attention at each length on the same deterministic synthetic single-layer data (all 32 heads, seed 17), elementwise atol and rtol 2e-5. Reject on nonfinite or missing data. Require full P1 smoke numerical checks separately. No long-context full-model or physical timing claim. Lead implements and tests, independent reviewer checks arithmetic and code.

### C-0092 bounded attention

Run python -m simulations.residency and python -m simulations.packed --full --generate 1 --online --receipt dist/new-stream-test. The C++ recurrence updates running maxima, sums and weighted values on four-position chunks. The history remains host-backed. The ledger models pinned prefix placement across all 36 layers and no persistence after completion. Independent review checked the ledger and recurrence. Next compare actual half-precision KV storage against the frozen full-precision trace before crediting savings.

### P1 FP16 KV registration

Repeat C-0092 with IEEE binary16 backing keys and values, round to nearest ties to even, retaining the FP32 four-position staging and FP64 running state. Reject nonfinite conversion. Freeze prompts 1000,1001,1002 and greedy feedback, require the same argmax at every position as the single-sequence reference in experiments/phase2/online-check.json (the C-0085 sequence). Compare against original FP32 NumPy full logits at all four positions using RMSE <=0.15, maximum <=2, cosine >=0.999 and finite values. Keep C-0085 2e-5 absolute and relative intermediate checks as a separate strict gate and preserve failures. Predict final gate passes and strict intermediate gate fails. Compare FP16 conversion to NumPy on synthetic KV and compare all C-0092 lengths to the original FP32 synthetic attention for descriptive error. Require half backing bytes and no SRAM credit for shrinking staging. Do not select precision for other workloads. Independent reviewer checks scope, implementation and arithmetic.

### C-0093 mixed precision

Run python -m simulations.precision, python -m simulations.packed --full --generate 1 --fp16-kv --receipt dist/new-half and python -m simulations.half_audit dist/new-half. The final audit checks the frozen sequence and argmax directly. The original FP32 intermediate gate remains separate. Native half-vector construction failed under local g++, so Binary16 explicitly encodes ties to even. NumPy comparison covers all finite half patterns, signed midpoints and neighbors, random inputs and invalid values. The auditor confirmed recurrence scope, rounding and capacity and identified the need for the direct ID check, which the lead ran. Keep the FP32 default pending broader evidence.

### P1 memory-side attention registration

Start at ced0f5f8. Replay C-0092 synthetic inputs plus lengths 2,3,8,9,16,64,256. Compare FP32 external backing with central execution, central execution pinning the first four positions, and external backing with memory-side online attention. One layer, 32 heads, latest query per length, cold history filled once. Charge every KV write, read and crossing of the processor-memory link. Report both last-step bytes (including its append) and total initialization writes separately. For memory-side execution send the 4096-element FP32 query and return the 4096-element output. Use bounded four-position staging and the same numerical recurrence. Predict strictly lower last-step link payload for memory-side versus fully external central execution above length four only, with identical backing reads, and no link advantage against pinned central through eight. Reject each on contrary counts or any output mismatch versus C-0092 online FP32. Verify real layer-zero probes of the frozen four-position smoke fixture separately. No speed claim. Lead implements and validates. Independent reviewer checks counters and cost omissions.

### C-0094 interface check

Run python -m simulations.packed --full --generate 1 --placement nearby --receipt dist/new-near and python -m simulations.memory_check dist/new-near/trace.f32. The placement option also accepts central and pinned. Run check_full(Path("dist/new-near")) from simulations.memory_check for the full check. The first three fields of nearby.traffic are token index, instruction index and layer. Then come local writes and reads, backing writes and reads, outbound and inbound link bytes. Initialization totals in memory-side.json already include the final append. Do not add it again. The four-position Qwen check reproduced all probes and logits, but the memory-side link moved 5,898,240 bytes versus 4,128,768 external central KV bytes across 36 layers. These exclude model weights. A reviewer checked the single-layer counters independently. Next test how much compute rate the remote side needs before any link saving can reduce service time.

### Memory-side service registration

At 999b580 replay all synthetic C-0094 lengths for one FP32 step. Compare central external and nearby only. Use one cycle domain. Charge a single 8,192 B append (link then backing), then central 16,384 B query read and final result write at 128 B/cycle each. Nearby also sends query and returns result over the link. Each link transaction costs 12 cycles plus payload at 16, 32 or 64 B/cycle. Each backing transaction costs 12 cycles plus payload at 32 or 128 B/cycle. Stream chunks of at most four positions. Each chunk uses a backing transaction, then link transaction only centrally, then stage write and read at 128 B/cycle each, then compute. Compare blocking service with a two-slot pipeline: reserve the slot before backing, hold through compute, independent single servers for backing, link, staging and compute, FIFO, no bypass. Charge 32 heads per position, 128 dot and 2 times 128 update lane operations per head plus two exponentials. Central 128 lanes, nearby 32,64,96,128; eight exponentials per cycle, serialized after arithmetic. Add 32 cycles of command overhead per step on both sides. Count only steady kernel work plus named fixed overheads. Predict 64 nearby lanes lose at 4096 on the blocking 32 link and 128 backing while 128 nearby lanes win there. Predict pipelining changes at least one sign including ties on this length across the grid. Reject each prediction separately. Independent reviewer checks resource bounds and numerical conclusions. No physical service, area, power or end-to-end inference claim.

### C-0095 transport sensitivity

Run python -m simulations.memory_service and python -m unittest simulations.test_memory_side. Each nearby array in service.json follows ascending lane count 32, 64, 96, 128. The independent reviewer reproduced all counts and checked reservations. The P1 inspector compares both service modes. The additional remote state and link endpoint must be priced before selection. No comparative hardware speed follows.

### P1 matched lane and cost registration

At 508e1d2 replay one modeled single-request feedback step per synthetic C-0095 length. Take position one of the C-0082 P1 trace and remove KV_WRITE and ATTENTION events entirely. Replace them with 36 serial C-0095 append plus attention services, blocking and pipelined separately, link 32 B/cycle, backing 128 B/cycle. All other events use original P1 defaults except central MAC rate. Compare central 128 lanes, fixed-total splits 96+32, 64+64, 32+96 and added engines 128+32/64/96/128. Share one remote engine across layers. No prefill, overlap across layers, or host time. Validate non-KV times against event replay. Require static storage within 4 MiB including scratch at both ends for offload, FP32 history external, and report extra units and storage. Predict the added 64-lane engine improves modeled step cycles at 4096 for both service modes but 64+64 loses there for both. Reject separately. Report earliest tested crossover for fixed-total alternatives if present. For added 64 derive break-even proportional area overhead at equal clock and extra non-link energy in link-byte equivalents at equal energy per byte. No credit for reduced backing reads. No absolute PPA claim. Independent reviewer checks assumptions and arithmetic.

### C-0096 matched step result

Run python -m simulations.step_budget and python -m unittest simulations.test_step_budget. Each of 272 rows replaces the KV writes and attention operations in a single position-one P1 step with C-0095 services. Arithmetic service for the other instructions changes with the retained central lanes. Remote resource additions include an eight-exponential-per-cycle engine, one or two four-position staging slots, 32 FP64 running states and FP32 query/result buffers. The allocation retains central fallback and all backing bytes. Central smaller than 128 lanes has no fallback timing credit. Area headroom equals central cycles divided by alternative cycles minus one. Link-byte headroom is a signed dynamic energy threshold assuming a common cost per byte across directions. It is not a power estimate. Extra logic, leakage and clock effects are unpriced. No compatible cell library or synthesis executable was present on the inspected repository path and PATH.
Independent review reproduced all 272 arithmetic rows and tested-length crossovers. No area or energy calibration was performed.

### Generic logic engineering probe

The standalone simulations/logic/stream_control.v is an experimental request sequencer for the existing four-position attention stage. It issues the next chunk descriptor only when accepted, including short tails. Synchronous reset discards work. It accepts lengths 1 through 40960 and does not accept a replacement on the final handshake. This is separate from the C++ interpreter and is not RTL promotion.

Reproduce with optional yowasp-yosys==0.71.0.0.post1285 (run here with yowasp-runtime 1.96 and wasmtime 47.0.1, RAYON_NUM_THREADS=2). Run python -m simulations.logic_check. Yosys 0.71 first reproduced one AND gate. A 12-step SAT check and separate reset, transition and output proofs relate the cursor and outstanding count to an independent monitor for arbitrary binary inputs. A temporary mutation that ignored ready failed as required. No liveness guarantee when ready stays low. The uninstrumented generic synth -noabc result in experiments/phase2/logic.json has 32 enabled synchronous-reset flip-flops and 264 combinational cells. No mapped area, clock, memory, transport PHY, compute engine, physical power or FPGA result is implied. Tool setup was isolated to a temporary directory.

### P1 packed operand logic registration

At b4b6329 use the optional Yosys 0.71 generic synth -noabc flow for two combinational block-resident decoders, Q4_K and Q6_K. Compare one random-access lane with sixteen adjacent aligned outputs (16 choices per block) in each format. Include selection, scale times code integer product and Q4_K minimum index. Keep block FP16 factors external, reconstruct FP32 with the netlist outputs and require numerical equality with gguf 0.19.0 on every element of the first 64 contiguous blocks of blk.0.attn_q.weight and blk.0.attn_v.weight respectively plus 64 deterministic synthetic blocks per format at seed 17. Reject on any mismatch or missing output. Predict fewer generic cells per output for the aligned bundle than one indexed lane in both formats. Compare 128-output service assuming one cached block and eight parallel aligned bundles with one-pass block refill through 128 B/cycle; charge the full raw block, registers separately and no cross-block packing. Report bandwidth lower bounds independently of mapped logic. No area, clock, full dequantizer or fabrication claim. Independent reviewer checks mapping and estimates.

### Packed operand result (C-0097)

Use the control probe tool versions above, gguf 0.19.0 and the SHA-checked dist/q.gguf. Run python -m simulations.operand_check and python -m unittest simulations.test_operand. The script evaluates little-endian bit planes through the synthesized gates. The artifact records counts on successful equality checks only. The sixteen-output alignment reduces generic cells per output in both formats.

Eight independent copies before joint optimization imply 22,560 Q4_K or 52,352 Q6_K generic cells for 128 outputs. Single raw block storage adds 1,152 or 1,680 bits respectively. Without packing, both need two 128-byte bus cycles. Assuming one issue per cycle and no simultaneous refill, two issue cycles plus two refill cycles deliver 256/4 = 64 outputs per cycle. Perfect overlap with twice the block storage would allow 128 after fill. No timing closure, sustained bandwidth or mapped area has been demonstrated.

### P1 block service registration

At d278f92 replay the first checked P1 token including output projection. Replace only MATVEC tile service. Retain two 16-row tile buffers, 12-cycle setup and 32 B/cycle DMA, sweep 64 and 128 B/cycle. Each 256-weight block takes two local 128 B beats without packing. Compare one vs two 210-byte block slots, two decode cycles then two MAC cycles per block, serial arithmetic with slot held through MAC. Also test a fused two-cycle decode/MAC bound. Write back tile outputs after all blocks. No block overlap across tiles. Compare dedicated tile banks vs one shared port reserving the entire tile compute interval against DMA. Require equal useful work, traffic and capacity compliance. Predict under 1% whole-step cycle saving from the second slot at 32 B/cycle with dedicated banks, over 10% at 128 B/cycle for both arithmetic modes. Reject each prediction independently. Check closed forms against explicit events and independent arithmetic. No claim of achievable frequency or physical speed.

### Block service result (C-0098)

Run python -m simulations.block_service and python -m unittest simulations.test_block_service. The two entries in each cycles array use one then two block slots. The 210 additional bytes cover either format. For B blocks per tile and A arithmetic cycles per block, serial refill costs 2B cycles and overlapped refill exposes only two startup cycles because A >= 2. Add BA and one writeback cycle. Dedicated DMA overlaps successive tiles while shared service serializes them. All 12 paired rows were independently reconstructed from the stream taking 237,300 fixed cycles as given.

At 32 B/cycle with dedicated tile banks the predicted saving below one percent held only at the fused bound (0.1509%). Serial arithmetic saved 18.2759%. For Q4_K the DMA payload takes 4.5 cycles per block on average before setup, less than six cycles of serial service. At 128 B/cycle both savings exceeded ten percent. Avoid choosing slot count until testing earlier release into a costed decoded latch and accounting for arithmetic pipeline latency.

### P1 decoded latch registration

Freeze C-0098 first-token dedicated tile banks and bus sweep at c5745b9. Compare late vs early packed slot release (after MAC vs after decode), one or two 210-byte packed and one or two 1024-byte decoded FP32 block slots. Each slot is exclusively owned from start of fill to end of last use. Separate two-cycle refill, two-cycle decode and non-overlapping MAC jobs of two or four cycles per block. Preserve issue order, traffic, tile drains and capacity. Include every decoded slot even for serial service. Check late one-decoded two-cycle MAC against C-0098 serial and verify schedules independently. Predict early 1+1 ties late 2+1 at every bus and MAC cost, and early 2+2 saves over 25% of step cycles versus early 1+1 at 128 B/cycle with two-cycle MAC but under 1% at 32 B/cycle. Reject separately on any miss. Report Pareto sets for cycles and slot bytes at each operating point. No physical speed or FP reduction equivalence claim.

### P1 decoded latch result (C-0099)

Run python -m simulations.latches and python -m unittest simulations.test_latches simulations.test_block_service with gguf available. The archive reports all 48 schedules. Slot notation counts packed then decoded blocks. Base allocation is 1,622,400 bytes. Charge 210 bytes per packed slot and 1024 per decoded slot, including the first decoded slot previously implicit in serial timing. FP32 staging requires 16,089,088,000 bytes each way per first token. This is internal register traffic, separate from external packed weights.

Early release hides a two-cycle refill inside the previous MAC with only one packed slot and one decoded latch. All registered predictions held. At 128 B/cycle and two-cycle MAC, early 2+2 costs another 1234 bytes and reduces cycles from 63,398,985 to 32,132,217. At 32 B/cycle the reduction is only 119,622 cycles. With four-cycle MAC, early 1+2 attains the fastest time at all three bandwidths. Price the simultaneous 512 B/cycle decoded write and read paths before promoting a pipeline.

### P1 port budget registration

At 8305ae6 use C-0099 early 2+2, two-cycle MAC, dedicated tile banks and 32/64/128 B/cycle DMA. Compare 128/256/512 B/cycle FP32 shared (alternating whole-block write/read) and separate equal-width read/write paths. Stage time is max(2,1024/width) cycles per block for both stages. Also test a single registered forwarding path of the same width, no decoded block store, two packed slots. Each beat captures on one edge and is consumed next cycle with simultaneous replacement. No stalls except refill and tile drains. Preserve 256 weights per block, two-cycle refill and tile writeback. Check against C-0099 and tag order. Predict matched aggregate shared 512 and separate 256 differ by under 1% at all DMA rates. Predict forwarding 512 beats separate 256 by over 25% at DMA 128 and under 1% at DMA 32. Reject separately. Report slot storage, internal payload and cycles. Aggregate interface width is a proxy only. No timing closure or physical cost claim.

### P1 port budget result (C-0100)

Run python -m simulations.port_budget and python -m unittest simulations.test_port_budget with gguf available. The archive covers 27 combinations. Each row moves 16,089,088,000 decoded bytes from producer to consumer. The block store writes then reads that payload. Forwarding carries it once along the direct path with a register capturing each beat. At 512 B/cycle this costs 932 bytes including both packed slots versus 2468 bytes with decoded block storage. Synthetic FP32 tests replay capture and consumption on the same edge with the old value consumed first.

All predictions held. At DMA 128 forwarding 512 used 32,053,601 cycles compared with 63,713,449 for separate 256. At DMA 32 the saving fell below 0.16 percent. Forwarding and separate 512 differ by only one drain cycle per tile. The result depends on width accounting and uninterrupted service. Test backpressure and reduction scheduling before treating the direct path as viable.

### P1 FP32 reduction registration

At 1a5126a change only P1 MATVEC dots from sequential double accumulation to separate FP32 products, adjacent balanced binary tree within each 128-weight beat then ordered FP32 sum of beat totals from zero. Disable contraction. Run SHA-checked Qwen3-4B all 36 layers on fixed IDs 1000 1001 1002 88, no generation. Predict every position passes existing NumPy logit gates and every first-layer trace passes existing 2e-5 absolute plus relative tolerance. Reject separately, record all misses. Compare C-0100 forwarding 512 under row-major issue with one registered beat, one cycle multiply, seven one-cycle pipelined tree levels and final dependent add latencies 1, 2, 4 cycles (one pipelined adder). Stall admission on same-row hazard, drain each tile, preserve DMA sweep. Predict latency four costs over 2x latency one at DMA 128 and under 2x at DMA 32. Require no lost or reordered tags. Arithmetic latency assumptions are illustrative.

### P1 FP32 reduction result (C-0101)

With gguf 0.19.0, single-thread BLAS, g++ and the checked model run python -m simulations.packed --full --tree --tokens 1000 1001 1002 88 --receipt NEW_DIRECTORY. Compare check.json and execution.json with tree-check.json and tree-execution.json under experiments/phase2. The trace digest covers the local FP32 trace. The default keeps the double dot. The tree run passed both gates. A subsequent CLI fix makes intermediate-only tree failures exit nonzero after recording evidence.

Run python -m simulations.reduction and python -m unittest simulations.test_reduction. First admission follows two refill cycles and one registered transfer. For m beats per row and latency L, tile cycles are 3 + 16(m-1)L + 15 + 8 + L + 1 including drain and writeback. At latency four the 31,424,000 beats encounter 90,498,432 admission stalls before DMA overlap. Evaluate interleaved rows next, charging packed storage and bank traffic while preserving each row's summation order.

### P1 row context registration

At fb16f58 keep C-0101 latency four, first token, dedicated tile banks and DMA sweep. Round robin 1, 2, 4 or 8 rows within each 16-row tile, both halves of a 256-weight block across the group before the next block column. In-order refill of alternating packed banks each holding R 210-byte slots. Refill each block in two cycles, release its slot after second capture. Compare independent read/write ports against a single shared packed array port (two contiguous refill cycles immediately before each first capture, no overlap with any capture). One 512-byte forwarding register, one FP32 accumulator per tile row. Require R=1 independent replay matches C-0101, ordered tags and bitwise equal synthetic FP32 row totals for every archived width (NumPy seed 17 per width, normal FP32 weights then vector). Predict independent R=4 saves over 50% vs R=1 at DMA 128 and under 40% at 32. Predict shared R=4 loses at least 25% of independent R=4 throughput at 128. Report cycles, stalls and storage, reject separately. No physical port cost or whole-model rescore.

### P1 row context result (C-0102)

Run python -m simulations.row_context and python -m unittest simulations.test_row_context simulations.test_reduction with gguf available. For each group of R rows the scheduler visits each row's first half then each second half, in increasing block column order. The admission counter includes refill and dependency gaps after first admission, before DMA overlap. With independent ports R=4 incurs three startup gaps per tile (235848 total) versus 90498432 gaps for R=1. R=8 increases startup gaps to seven per tile and adds 1680 bytes over R=4. Four contexts require 1680 packed bytes, 512 forwarding bytes and 64 accumulator bytes above the fixed base. These counts exclude pipeline registers and control.

All predictions held. At 32 B/cycle the independent two-row case is only 115574 cycles slower than four rows while saving 840 bytes. At 128 B/cycle four rows lead but depend on concurrent packed access. Test a banked single-port implementation and activation delivery before committing to a context count.

### P1 bank and activation registration

At 311dc41 keep C-0102 row order, four-cycle final add, tile drains and DMA sweep. Compare R=1,2,4,8 with two alternating single-port packed banks. Fill an entire group in 2R cycles before capture, each bank unavailable until its final capture ends. The other bank may refill concurrently. Deliver activations from the resident input latch over a separate 64/128/256/512 B/cycle path into two alternating 512-byte registers, starting at tile cycle zero. Compare reload per issue and reuse over R consecutive rows. Hold through last issue cycle inclusive. Require tag and port checks. Predict at DMA 128 with 128 B/cycle activations and reuse R=4 stays within 5% of C-0102 independent R=4, saves over 50% vs banked R=1, and cuts activation payload by 75% vs reload. Predict at activation 64 and DMA 128 R=8 beats R=4 by over 20%. Reject independently. Count storage and traffic. No mapped area or clock assumption beyond equal cycles.

### P1 bank and activation result (C-0103)

Run python -m simulations.activation and python -m unittest simulations.test_activation simulations.test_row_context with gguf available. The archive covers 96 first-token schedules. Each packed bank holds R blocks and accepts two refill beats per block. A second pair of registers feeds the same 512-byte activation to R successive rows under reuse. The activation counter measures bytes from the resident input latch into those registers. It excludes the unchanged 512 bytes per issue from registers to arithmetic. External MATVEC payload stays at 2,490,539,520 bytes.

All registered predictions held. At DMA 128 and activation 128, four rows require 3280 extra bytes and finish in 33,390,073 cycles. At activation 64, eight rows reduce cycles by 47.19 percent relative to four but require 4960 bytes. Control, wiring and internal arithmetic pipeline registers remain unpriced. Next verify actual P1 projections under rotated execution and test whether the same implementation can switch context count without changing results.

### P1 functional rotation registration

At e8ec2a9 extend the C-0101 C++ tree executable with runtime four and eight row rotation for ungrouped MATVEC. Run SHA-checked Qwen3-4B 36 layers on IDs 1000 1001 1002 88. For each width require every projected FP32 output bitwise equal to the existing serial projection_dot on the same weights and input, all 1012 MATVECs, identical instruction stream after newline normalization and identical C-0101 trace SHA. Reject any miss separately. Count actual row outputs and 512-byte activation copies under reuse, compare against C-0103 per token. This tests functional operation order and payload, not physical timing or register allocation.

### P1 functional rotation method

Run python -m simulations.rotation with the checked dist/q.gguf, gguf 0.19.0, single-thread BLAS and g++ C++20 with contraction disabled. The Python execute API accepts tree=True, rotate=4 or 8, group=1. The default remains unchanged. Each row context retains one FP32 total. Each 256-weight column is decoded across the group. For each half the interpreter copies one vector of 128 FP32 inputs and consumes it across all rows before advancing. Functional host buffers include packed rows and decoded scratch. Their allocation does not implement the timing model's physical bank layout.

The first run (rotation.jsonl) checked total bytes and used the same decoded weights for serial reduction. Review identified the aggregate counter's inability to detect offsetting token errors. The revised audit (rotation-tokens.jsonl) separately traverses each packed row for reference decoding, retaining the shared block decoder, and checks each token's payload. Both compare with the frozen C-0101 trace hash and normalized P1 instruction stream. Run python -m unittest simulations.test_rotation for small Q4_K and Q6_K file traversal tests without the model or gguf. The same test process switches 4 to 8 and back to 4.

### P1 bank controller registration

At 9d1de27 synthesize the packed bank address and ready/valid controller only, using the C-0097 Yosys generic flow. Select R=4 or 8 at synchronous reset. Each bank receives 2R sequential beats (two per row), then supplies R low halves and R high halves. Check all reachable post-reset binary states against a FIFO monitor for every valid, ready and mode input, including reset, bank exclusivity, order and stall stability. Require a mutation advancing reads without ready to fail. Predict continuous traffic delivers one capture per cycle after 2R fill cycles and a selectable controller uses fewer generic cells than two separate fixed controllers combined. Count registers and logic separately. No data memory, activation, arithmetic, asynchronous reset, mapping or liveness claim under permanent stalls.

### P1 bank controller result (C-0105)

Use the C-0097 Yosys 0.71 environment and run python -m simulations.row_control and python -m unittest simulations.test_row_control. The verifier evaluates synthesized gates and register transitions directly. Each node pairs register bits with FIFO head, tail, depth and mode. For L=2R transfers per bank, two bank orientations each admit L squared simultaneous cursor combinations plus L empty and L full combinations. All 16 binary reset, mode, valid and ready combinations were evaluated at each node. Fixed four and eight rows gave 160 and 576 nodes, selectable gave 736. The control-only cost comparison passed. A controller reset is not a safe context switch with outstanding data. A drained boundary and data-path check remain open.

### P1 drained rotation registration

At 988c4cb couple the synthesized row controller with an optional synchronous drain handshake to behavioral packed memory and arithmetic. Request only after final input of a tile, hold next mode until acknowledgement. Require acknowledgement exactly when requested, no full or partial bank remains and external pipeline idle. Change mode only on that edge. Replay first 16 rows of layer zero Q, V, Q at R=4,8,4 with RMS-normalized token 1000 from SHA-checked Qwen3-4B. Run continuous and deterministic stalled producer/consumer schedules. Require all accepted packed bytes, FP32 activation tags, beat order, and FP32 tree outputs bitwise equal to direct row replay in both runs. Charge one forwarding stage and 12 cycles from issue to completion, four-cycle row recurrence. Reject any early acknowledgement, lost data or timeout at 10000 cycles per tile. Require a mutation ignoring pipeline idle to fail. Report cycle counts for this harness only. No physical timing or mapped memory claim.

### P1 drained rotation result (C-0106)

Use the C-0097 environment and run python -m simulations.drain and python -m unittest simulations.test_drain simulations.test_row_control. The optional DRAIN interface samples the next mode on acknowledgement. Assert request after the final complete input group and hold it with stable mode until acknowledgement. Input is blocked during request. Reset still discards data. The test probes partial groups transiently to check refusal.

The harness supplies the first 16 rows of layer-zero Q, V and Q with RMS-normalized token 1000. The stalled producer skips new offers at residues 2 and 3 modulo 7 and holds outstanding offers. The consumer pauses at residues 1 through 3 modulo 11. Counts include the acknowledgement edge and exclude initial reset. Both runs passed, including explicit bank and lane checks, activation tags derived from read progress and final output equality. The independent reviewer reproduced timing, not numerical results. The 83-cell count in C-0105 applies only to the original interface.

### P1 issue controller registration

At cc7f22f extend the synthesized C-0106 design with a one-entry forwarding valid bit, issue-side activation and row tags, and completion tracking for a fixed 12-cycle nonstalling arithmetic pipeline. Replace external idle with internal tracking. Keep downstream ready external. Retain the C-0106 Q/V/Q data, stalls and acceptance checks. Require cycle equality of bank outputs, issue tags, completion pulses, idle and acknowledgement with the behavioral schedule and identical receipts. Predict no extra cycles. Reject any mismatch. Require failure when completion is one cycle early. Check all P1 widths 2560, 4096 and 9728 at both rotations with synthetic transfers. Report generic cell overhead versus the drained interface. No physical timing or variable-latency claim.

### P1 issue controller result (C-0107)

Use the C-0097 environment. Run python -m simulations.issue and python -m unittest simulations.test_issue simulations.test_drain simulations.test_row_control. ISSUE adds forwarding occupancy, row and 128-element column indices and a retirement pulse 12 cycles after each accepted issue. The retiring operation can complete on the acknowledgement edge. In this interface out_ready describes arithmetic acceptance and slot_ready governs bank reads. The full comparison uses width 2560. Widths 4096 and 9728 also have synthetic tag and pulse checks.

An initial next-state expression led the gate evaluator to encounter an undefined mux input. Explicit counter transitions allowed replay. A stricter structural check still found an undefined input on a register data mux. The simulator rejects any evaluated undefined bit, verified by injecting one at the issue output. All registered replays passed without consuming one. This does not establish unreachability for arbitrary inputs. The selectable issue design uses 193 generic cells versus 96 for C-0106. Test variable completion latency before using this scheme with stallable arithmetic.

### P1 arithmetic hold registration

At c4a0eee add a global arithmetic advance input to the C-0107 issue design. When low freeze all 12 stages, including retirement, forbid new arithmetic issues but allow an empty forwarding register to fill. Replay C-0106 continuous and stalled Q/V/Q with no holds, periodic holds (cycle modulo 9 in 2,3,4) and a 17-cycle hold starting on the last scheduled retirement of each tile. Reset cycle numbering at each tile. Require unchanged no-hold receipts, same bitwise output and accepted byte counts throughout, retirement after exactly 12 active advances from issue, no early acknowledgement and exactly 17 extra cycles per final hold. Predict periodic holds increase continuous tile cycles by 40 to 55 percent. Require a mutation discarding the blocked final result to fail. Report generic cell costs. This models synchronous global stalls only.

### P1 arithmetic hold result (C-0108)

Run python -m simulations.hold in the C-0097 environment and python -m unittest simulations.test_hold simulations.test_issue simulations.test_drain simulations.test_row_control. HOLD extends ISSUE with synchronous advance. Wall-clock cycles govern source and sink stalls. Only advancing cycles count toward arithmetic retirement and row recurrence. Forwarding may capture while empty. A blocked last stage prevents acknowledgement.

The first harness attempt paused the first due result after final issue, which could be an earlier operation. The dropped-result mutation then failed at retirement instead of the expected premature acknowledgement. The corrected harness requires exactly one pending result due now. All schedules were rerun. A separate single-group regression checks every completion and the exact final 17-cycle hold at both rotations. Continuous periodic overhead was 48.39 percent for Q and 47.28 percent for V. The additional five generic logic cells cover control only.

### P1 local backpressure registration

At 73132a0 replay the six C-0108 periodic cases. Treat wall residues 2,3,4 modulo 9 as unavailable retirement. Compare unconditional global hold, global hold only on occupied blocked output and local backpressure through eight elastic multiply/tree stages feeding a lockstep four-stage accumulator. Freeze those four stages together on occupied blocked output. No extra queue, single beat per stage. Preserve forwarding, source and issue pauses and tile timing. Require original global counts, exact Q/V/Q payloads, ordered retirement, four accumulator advances between dependent entries, and no loss or early drain. Predict local saves under 5% against unconditional global for continuous sources and over 10% for stalled sources. Also report differences versus occupancy-aware global and minimum pipeline payload storage. Behavioral comparison only, no timing closure.

### P1 local backpressure result (C-0109)

Use the C-0097 environment. Run python -m simulations.elastic and python -m unittest simulations.test_elastic. Replay moves FP32 products through seven adjacent reduction levels and four accumulator stages. Retirement precedes new accumulator entry on the same edge. An empty upstream stage may accept a result while later stages stall. The last four stages share one enable to preserve dependent add spacing.

Every policy reached 12 occupied stages. The arithmetic payload lower bound for these stages is 128+64+32+16+8+4+2+1+4 = 259 FP32 words or 1036 bytes, excluding tags, valid bits, internal adder state, forwarding and control. No extra queue was modeled. Local control saved 0.79 and 0.58 percent versus unconditional global hold on continuous Q and V and 26.67 and 25.82 percent with additional stalls. The stronger occupancy-aware baseline erased the continuous advantage. Test frequency break-even and phase sensitivity before adopting local enables.

### P1 enable logic and phase registration

At 7aef3be synthesize the combinational enable fanout for occupied global, local ripple and local balanced suffix reductions with Yosys generic synth -noabc. Require all 8192 occupancy and sink patterns per network match C-0109. Count cells and longest gate depth from any input to any enable, ignoring wires and load. Predict balanced depth below ripple. Sweep C-0109 Q and V separately with all 7 source, 11 issue and 9 retirement offsets added to tile-local cycles, plus nine retirement phases with continuous offers and issue. Check phase zero against C-0109. Report paired cycles, median and worst local frequency-loss budget 1-local/occupied at equal time. Predict every intermittent phase saves over 5% cycles for both rotations and no continuous phase saves over 1%. Reject separately. No absolute frequency or mapped timing claim.

### P1 enable network result (C-0110)

Use the C-0097 environment and run python -m simulations.enable_cost and python -m unittest simulations.test_enable_cost. Networks in the archive are occupied global, local ripple and local balanced, in order. Each cycle pair is occupied then local. Source, issue and sink offsets increase lexicographically with sink fastest. Continuous runs vary only sink. The sweep consumes synthesized truth tables with packed bank cursors and occupancy bits, without rerunning numerical projections. The budget array records minimum, median and maximum of one minus local cycles divided by global cycles.

All three predictions held. Local control has zero frequency headroom for continuous tiles. Across the tested intermittent phases it remains faster if its clock loss is below 11.09 percent under the same cycle-relative stalls. The balanced network removes four levels at a cost of 22 more generic gates than ripple. Keep both local and global options until evaluating realistic mixed workloads and implementation delays.

### P1 mixed tile registration

At 15ce2e4 combine C-0110 paired cycles as a derived serial tile mix. Weight each phase uniformly within each condition, Q and V equally by tile count by default. Mix continuous and intermittent mean cycles by tile fraction before taking ratios. Sweep both fractions from 0 to 100% in 1% steps. Derive time ratio local / occupied as mean local cycles divided by mean occupied cycles and relative local clock. Predict at equal Q/V, 50% intermittent and 5% local clock loss local is faster, but at 10% loss slower. Check 0%, 5% and 10% losses, exact tie handling and crossover fractions. No actual request distribution, overlap or mapped timing claim.

### P1 mixed tile result (C-0111)

Run python -m simulations.mix and python -m simulations.p1_view. Open dashboard/processor/p1.html#mix offline. The four totals pairs are Q continuous, Q intermittent, V continuous and V intermittent. Each condition is normalized to 693 phases by repeating each continuous phase 77 times. First-win arrays are indexed by Q share from 0 to 100. Exact integer comparisons preserve ties. At zero loss the 101 continuous cases tie. At equal Q/V and 50 percent intermittent the break-even clock reduction is 6.81 percent.

The dashboard is a derived scenario calculator independent of the instruction replay. Chrome offline checks at 390 and 1280 pixels covered the default, tie, crossover, slower and reset states. Measured request traces and mapped clock limits remain open.

### P1 request enable registration

At 3e89f24 replay all four serial P1 positions (three prompt, one feedback), retaining original non-MATVEC cycles, KV and instruction order. Substitute C-0110 occupied vs elastic service for every 16-row projection tile. Use four contexts for all projections, 16*width/128 beats, tile-local zero-offset C-0109 continuous or intermittent pattern throughout each request. Require width 2560 receipts match C-0110. Keep one issue plus ceil(4*width/128) input cycles per projection, one output beat per tile after drain, double tile buffering, 12 setup plus ceil(packed bytes/bus) per tile. Sweep MATVEC DMA 32/64/128 B/cycle. Check explicit event replay against closed form, same counters, capacity and all 2788 instructions. Predict under 5% total cycle saving at DMA 32 and over 10% at 128 for intermittent service, under 1% at all continuous rates. Reject separately. Report prefill, decode, external bytes and equal-time frequency margin. Stalls are injected and local activation delivery assumed available. No wall-clock inference claim.

### P1 request result (C-0112)

Use the C-0097 environment. Run python -m simulations.request_enable and python -m unittest simulations.test_request_enable simulations.test_enable_cost simulations.test_mix. Pairs in request-enable.json list occupancy-aware global then elastic. The non-projection and projection setup costs are 237300, 251160, 265020 and 278880 cycles across positions. A single writeback cycle follows each tile's final retirement. The 1651292-byte payload allocation includes activation registers and arithmetic payload but excludes physical overhead.

DMA overlap removes nearly all intermittent benefit at 32 B/cycle. Preserve the simpler global policy as a baseline for bandwidth-limited designs. To inspect prefill and decode, run python -m simulations.p1_view and open dashboard/processor/p1.html#requestRun. Chrome offline checks covered both service patterns and all bus options at 390 and 1280 pixels.

### P1 joint request registration

At b2a27ca replay C-0112 with R=4,8 and finite C-0103 activation reuse. One separate activation path of 64,128,256 or 512 B/cycle fills two alternating 512-byte registers from tile cycle zero, register released one cycle after Rth issue. Keep both pause patterns, policies and three DMA rates. Require identical work, external bytes, capacity, no premature reuse and R4 path 512 cycle equality against C-0112. Predict at DMA 128 and intermittent elastic service R8 saves over 5% against R4 at path 64 but R4 wins at 128. Predict at DMA 32 the R8 advantage at path 64 stays under 5%. Reject separately. Extract nondominated designs by continuous and intermittent cycles, storage and activation path width per DMA rate. Report ties, no area or policy cost equivalence assumed.

### P1 joint request result (C-0113)

Use the C-0097 environment and run python -m simulations.joint and python -m unittest simulations.test_joint simulations.test_request_enable. Arrays in joint.json list continuous then intermittent cycles. Of 48 designs across three DMA rates, three per rate remain nondominated. They use local enables with four rows at 64 or 128 activation bytes per cycle or eight rows at 64. No equal objective vectors remain on a frontier. Wider paths tie 128 at four rows or 64 at eight rows on cycle counts but cost more width. Extra packed storage for eight rows is 1680 bytes. The counter for external traffic remains 9969432784 bytes.

Run python -m simulations.p1_view and open dashboard/processor/p1.html#joint. The panel shares the preceding request controls. Chrome offline checks at 390 and 1280 pixels exercised both rotation preferences. A fair physical comparison still needs activation routing and enable costs.

### P1 activation store registration

At e2db4e5 synthesize full two-slot activation stores for C-0113 frontier R4/64, R4/128 and R8/64. Each accepts consecutive 64 or 128 byte chunks, supplies one 512-byte vector R times and releases a slot after the final issue. Synchronous reset discards partial and full vectors. Require all output bits and write connections checked after Yosys generic synth -noabc, all reachable binary control transitions against an independent queue including backpressure and reset, and agreement with C-0113 Delivery on uninterrupted source with continuous and paused consumers (cycle modulo 11 in 1,2,3) for widths 2560,4096,9728. Predict 8192 payload registers and 4096 selection muxes for each. Report control overhead and direct fanout separately. Reject a swapped data bit. No routed area, energy or physical frequency claim.

### P1 activation store result (C-0114)

Use the C-0097 environment and run python -m simulations.vector_store and python -m unittest simulations.test_vector_store. The verifier traces both inputs of every synthesized output mux to distinct enabled registers and their corresponding chunk pins. It then evaluates all write enables, bank select and handshakes over the control product states from empty reset. For N chunks and R uses there are two orientations times N empty, NR one-full and R two-full cursor combinations. R4/64, R4/128 and R8/64 covered 704, 384 and 1280 transitions respectively.

Cycles in vector-store.json alternate continuous and paused consumers for widths 2560, 4096 and 9728. At width 2560 continuous delivery took 644, 324 and 328 cycles respectively. The 8192 payload bits correspond to the 1024 bytes already charged in C-0113. Wide output selection and enable distribution remain unpriced physically. Check integrated issue timing before translating standalone service into a request ranking.

### P1 joined control registration

At c1c825a synthesize a flattened fixed-mode top coupling C-0114 vector storage, C-0105 packed addresses, one forwarding valid slot and C-0110 local ripple enables across twelve valid stages. Replay all three frontier designs at the three archived widths with both C-0113 patterns. Reset before each tile. Require ordered matching of tagged activation contents and packed addresses on every issue, no lost, repeated or premature retirement and exact C-0113 service cycles and request totals at all DMA rates. Predict no extra cycles. Reject a mutation consuming activation without an accepted weight. Report generic cell counts. Arithmetic, packed data array and input scheduling remain behavioral.

### P1 joined control result (C-0115)

Use the C-0097 environment. Run python -m simulations.joined and python -m unittest simulations.test_joined simulations.test_joint. Yosys flattens the packed address controller, activation store, forwarding slot and local stage enables. The evaluator ignores scope metadata, verifies payload wiring as in C-0114 and moves uniquely tagged chunks through the resulting write and read connections. An independent check derives enabled stages from the last empty reduction slot when retirement is blocked. The request replay uses these service durations with the existing DMA model.

Service pairs list continuous then intermittent width maps. Totals list DMA 32, 64 and 128 in order. All predictions held for the isolated tile schedules. Next remove the free reset assumption and check safe back-to-back tile scheduling, including activation prefetch boundaries.

### P1 continuous tile registration

At fd1fb96 retain C-0115 designs, tags and pauses. Replay four consecutive 16-row tiles per width and pattern, one initial reset charged one cycle. Continue wall-clock phase across boundaries starting at zero after reset. Compare (1) withhold both producers for the next tile until the cycle after prior final retirement, (2) allow continuous activation prefetch only, (3) allow both streams continuously. No inter-tile reset or extra queue. Count retirement cycles and prefetch across boundaries. Retain all ordering, bank exclusivity and conservation gates. Predict joint streaming saves over 1% at width 2560 for each continuous design and activation-only saves under 1% there for R4/128. Reject separately. This isolates control service with resident inputs and immediate result acceptance when sink permits. Exclude DMA and writeback. No end-to-end speed claim.

### P1 continuous tile result (C-0116)

Run python -m simulations.continuous with the C-0097 environment. The joined controller runs without inter-tile reset. Boundaries are elapsed service cycles after the initial reset. Total cycles add one reset cycle. Early transfers include those accepted on the previous final retirement edge. The simulator caches identical netlist transitions within a design. The uncached R4/128 regression runs with python -m unittest simulations.test_continuous.

Joint prefetch reduced service cycles in all 18 comparisons. Activation-only tied withholding in both R4/128 and R8/64 across all widths and patterns. A shorter isolated handoff may disappear behind DMA. Next gate each producer on actual input residency and account for output commits before extending this conclusion to requests.

### P1 resident request registration

At 3021926 extend C-0116 drain and both policies across each C-0112 serial projection. Run three frontier designs at 32,64,128 B/cycle projection DMA and both patterns. Reset for one cycle per matrix, then start tile-local service clock at t=0 for the matrix, continuous thereafter. Two external staging slots, serialized 12+ceil(tile bytes/bus) DMA starting at t=0. Hold each slot until one independent 64-byte output writeback cycle immediately after last retirement. Both policies gate weight admission on full tile arrival. Activation data resident after setup. Drain gates both producers on previous writeback. Joint allows early activation and weight delivery, with distinct result slots. Keep original setup and non-projection service. Require conservation, capacity, identical work and C-0116 service equality with DMA and writeback disabled. Predict under 1% cycle saving at DMA 32 and over 1% at DMA 128 for R4/128 intermittent. Reject separately. Synthetic pauses and equal clock, no calibrated timing claim.

### P1 resident request result (C-0117)

With gguf and g++ C++20 run python -m simulations.resident and python -m unittest simulations.test_resident. The C++ occupancy replay charges one reset per matrix. A tile retiring at cycle t commits in t+1 and its slot can start a new DMA at t+2. The two 64-byte result slots are included in storage. The payload geometry repeats over the four positions. Fixed setup and other instructions retain their per-position costs. Each pair is drain then joint.

All six DMA 32 pairs tied. With intermittent service at DMA 128, joint prefetch changed the ranking between R4/128 and R8/64. At continuous input the same two joint configurations differed by only 8168 cycles on about 190 million. Avoid treating this as a stable ranking. Sweep relative phase and slot release policy before selecting either.

### P1 request rank registration

At e0fb1dc compare R4/128 and R8/64 joint prefetch on the C-0117 request. Release each of two DMA slots after result commit or on the cycle after its final packed beat is accepted into the separate packed banks. Keep two independent result slots and verify no third live result tile. Sweep DMA 32 and 128. For intermittent service test phase zero, all individual offsets of source (7), issue (11), sink (9) holding others at zero, plus 32 joint offsets (k modulo 7,11,9 for k=1..32), deduplicated. For continuous service sweep all nine sink offsets. Add offsets to t after matrix reset. Require C-0117 phase-zero agreement under commit release. Predict R8 faster in every tested intermittent DMA 128 case for both releases, and under 1% absolute difference relative to R4 at DMA 32 in both patterns. Report ties, ranges and negative cases. No random workload or clock evidence.

### P1 request rank result (C-0118)

Use the C-0117 environment, python -m simulations.rank and python -m unittest simulations.test_rank simulations.test_resident. The archive orders each pair R4/128 then R8/64. Release 0 retains staging through output commit and release 1 permits DMA reuse after the last accepted packed transfer. Both retain separate result slots. Offsets are source, issue and retirement in that order. Minimum and maximum are fractions of R4 cycles saved by R8.

All predictions held. The two release policies gave identical totals for every offset and design. At DMA 32 the largest absolute difference was about 0.00303 percent. Keep the simpler commit lifetime as baseline. At DMA 128 with intermittent input the narrow R8 lead remains sensitive to clock and routing. No general architectural winner follows.

### P1 mapped area registration

At 384483a map fixed C-0115 joined designs R4/128 and R8/64 plus separate matching packed weight register banks. Use Yosys 0.71 synth -flatten -noabc, dfflibmap and abc on the NangateOpenCellLibrary_typical.lib SHA256 8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1. Require a one AND2_X1 reference area 1.064, all instances characterized, independent sum of library areas equal to stat, 2R times 1680 bank bits, one row read and two masked 128-byte writes per 210-byte block. Sum separately mapped component areas. Predict R8 subset area exceeds R4 by over 10%, and R8 loses throughput per subset area at equal clock in all C-0118 intermittent DMA 128 cases. Compute common omitted area needed for parity. This is a register implementation and a library area proxy, excluding common compute, larger memories, placement and routing. No chip or frequency claim.

### P1 mapped area result (C-0119)

Use the C-0097 Yosys 0.71 setup and the [pinned research library](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/37cf6c775ba8b6fbbd9ab7255687e4a056564f32/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib). The file is external and checked by SHA256. Run python -m simulations.cell_area PATH_TO_LIB and python -m unittest simulations.test_cell_area. The first parser missed sequential cells with nested ff blocks. Splitting at cell declarations fixed the error. All mapped instances are accounted for apart from scope metadata.

For R4 and R8 cycles x and y and subset areas a and b, equal throughput per area requires common area (yb-xa)/(x-y). The range was 7357982 to 7389706 library units, assuming identical additional area and clock. This is a crossover, not a chip size estimate. Keep R4 as the register-based area baseline. Test whether R8 requires two entire groups of packed storage or can safely recycle rows earlier.

## Registration | R8 rolling packed slots

Freeze C-0117 joint commit-release replay at zero offsets across DMA 32/64/128, both issue patterns, same four positions. Compare R4/128 and R8/64 to R8/64 with eight slots. Write two parts per slot, permit low reads after both writes, release individually after high capture, no same-edge reuse. Require exhaustive reachable controller equivalence under arbitrary stalls and reset, unchanged baseline cycles and C-0119 area accounting (eight-slot store plus remapped joined control). Predict over 25% subset area reduction vs double R8 and strictly lower cycles times subset area than R4 at intermittent DMA128. Reject each on missed threshold. Equal clock only, no claim of physical speed or total area.

C-0120 passes the area gate and rejects the intermittent efficiency prediction. Reproduce with python -m simulations.compact PATH_TO_LIB using C-0119 dependencies and python -m unittest simulations.test_compact. Select compact.v in place of row_control.v for this R8 variant only. Route each three-bit lane directly to the concatenated bank and row of packed_store R=4. The controller checks all 1152 input transitions including reset. A mutation advancing without consumer readiness failed as expected. A second run reproduced the receipt. Independent review checked the lifetime equations, state count and arithmetic. Retain R4. Measure blocked writes and starved reads before adding slots.

## Registration | R8 slot depth and issue accounting

Freeze C-0120 six zero-offset request conditions. Replay R8/64 rolling 8 through 16 slots (absolute block index modulo depth), full R8 and R4/128. Match all C-0120 totals. Partition matrix cycles by first applicable condition: finished issuing (includes drain and reset), downstream blocked, issue mask closed, activation missing, weight missing, issued. Separately count producer offers blocked by slot ownership. Require conservation and no same-slot concurrent access. Predict at intermittent DMA128 that eight rolling slots incur more eligible weight misses than full R8 and that some depth 9 through 12 reduces both blocked offers and eligible weight misses versus eight and beats R4 cycles. Reject each on failure. Report all depths without inferring physical cost or causality from overlapping counters.

C-0121 supports testing nine and ten slots in hardware models. Run python -m simulations.depth and python -m unittest simulations.test_depth. Per request add fixed cycles once to drain, blocked, masked, activation, weight and issued. Early transfers and denied offers are overlapping observations. The latter counts cycles, including held offers. A second run reproduced the receipt and independent review confirmed all 66 sums. The sweep assumes modulo indexing without extra latency. R4 remains the physical cost reference. Test whether a cheaper scheduling change can recover issue opportunities within eight slots before buying another 1680 bits.

## Registration | R8 read-before-write turnover

Replay the six C-0121 zero-offset conditions with eight slots. Permit a same-address first write only on accepted high capture with old data visible through the edge. Require controller netlist equivalence for all reachable binary states and inputs, explicit old-value collision test on synthesized storage, and eight-slot baseline reproduction. Predict fewer cycles than eight and separately fewer than R4 at intermittent DMA128. Compare equal-clock cycles times C-0119 mapped subset area against R4 there (predict lower). Reject each missed inequality. Keep clock and payload forwarding unvalidated.

C-0122 passes the three turnover gates. Run python -m simulations.turnover PATH_TO_LIB with C-0119 dependencies and python -m unittest simulations.test_turnover. Define TURNOVER on the compact controller to allow same-edge refill. A second run reproduced the receipt. Independent enumeration found eight colliding transitions among 1152 tested, each an accepted final capture and first write. The checker rejected both a controller advancing under backpressure and turnover under the older exclusive contract. Directed storage tests used complementary first parts and distinct upper parts. No integrated forwarding or clock proof yet. Test phase sensitivity and how much clock loss would reverse the ranking.

## Registration | turnover phase robustness and clock budget

Freeze C-0122 intermittent DMA128 with commit release. Sweep all 7 x 11 x 9 projection-reset offsets paired with R4/128. Match C-0118 R4 at the 57 shared points and C-0122 at zero. Use the same mapped subset areas. Predict all 693 pairs favor turnover at equal frequency per subset area, and separately all retain this advantage after a uniform 0.5 percent frequency loss at fixed cycles. Reject each on any tie or loss. Report the full range of break-even frequency losses. Compare generic joined netlist logic depth to in_ready with and without turnover as a structural diagnostic only. No timing closure inference.

C-0123 passes both periodic phase gates. Run python -m simulations.phase_margin with C-0122 dependencies. Four single-threaded batches share the six logical processor mask. Columns are source, issue, sink, R4 cycles and turnover cycles. Break-even frequency loss equals 1 minus turnover cycles times turnover subset area divided by R4 cycles times R4 subset area. This rescales the whole request duration at constant cycles, including memory service. Independent rational arithmetic confirmed the strict counts and extrema. The 5 to 18 level change is within R8. Compare actual mapped paths against R4 before using the narrow margin to choose hardware.

## Registration | physical payload through the issue boundary

Use C-0122 R8 turnover and C-0119 R4 joined logic with eight packed slots. Add an explicit full 210-byte block forwarding register and high/low selector at capture, charging 82 bytes more than the earlier 128-byte payload allowance plus selector. Synthesize flattened generic logic. Stream 32 distinct blocks per design with continuous inputs, hold issue for the first 24 edges then use the intermittent issue and sink masks from resident.cpp. Require exact old block, half and activation at every issue, 64 issues and completions, same-address high capture and first write in R8, and rejection of a write-through mutation. Predict both designs pass. Map both integrated tops with C-0119 library and compare C-0123 cycles times new subset area, predicting all equal-clock pairs still favor turnover. No arithmetic or timing closure claim.

C-0124 passes the directed payload gates. Run python -m simulations.forward PATH_TO_LIB and python -m unittest simulations.test_forward with C-0119 dependencies. Full forwarding takes 1680 bits plus a half selector, replacing the 1024-bit data allowance in this design. Earlier receipts are unchanged. The new mapped areas include the collision monitor. A second synthesis and replay reproduced the receipt. Independent review checked collision times, cell areas and the conditional ranking. Timing, arithmetic results and completion identity remain outside this test.

## Registration | mapped load screen

Reproduce C-0124 mappings and cell counts. Sum typical input pin capacitances per net, adding 2 or 10 fF per output. Count drivers exceeding the maximum characterized load of a rise or fall delay table. Predict both designs exceed the range on at least one driver under both loads. Report in_ready combinational path estimates at fixed 40 ps input slew on each arc using bilinear interpolation, larger of rise/fall, ideal primary and register outputs, no wiring. Exclude out-of-range cones from timing conclusions. Check one AND2_X1 at a table knot. Fail closed on missing arcs. This screen cannot establish clock frequency or setup closure.

C-0125 passes both overload predictions and leaves the clock comparison unresolved. Run python -m simulations.load_screen PATH_TO_LIB using C-0119 dependencies and python -m unittest simulations.test_load_screen. ABC mapping in this environment did not expose a usable timing report. The alternative screen checks typical pin loads against Timing_7_7 tables and reproduces the AND2_X1 A1 falling arc at 40.9838 ps and 7.57217 fF (53.8394 ps). Reported counts cover loaded cell outputs, excluding primary drivers. A second mapping reproduced the receipt. Test explicit buffer insertion and charge its area before ranking.

## Registration | bounded fanout repair

Freeze C-0125 integrated maps. For each cell output with more than eight internal sinks, insert a single BUF_X1 root and recursively split sinks in netlist order into at most eight near-equal groups until each buffer drives at most eight pins. Keep external ports on their original nets and primary drivers ideal. Check every original pin through buffer contraction, unchanged ports, fanout and C-0125 control reproduction. Predict no cell output above the table maximum at either 2 or 10 fF, valid in_ready estimates for both, and strictly higher turnover throughput per buffered area for all C-0123 pairs at equal clock. Reject each on any exception or missed requirement. Charge 0.798 area units per inserted cell. Fixed 40 ps slew per arc, no physical frequency claim.

C-0126 passes the upper load, readiness coverage and equal-clock gates. Reproduce with python -m simulations.buffer_tree PATH_TO_LIB using C-0119 dependencies and python -m unittest simulations.test_buffer_tree simulations.test_load_screen simulations.test_cell_area. Trees are inserted in memory on the mapped cell graph. Pin contraction checks logical connectivity. Tests reject a changed source and a feedback loop. The readiness signal is a single endpoint. Compare less wasteful grouping and propagated transitions before adopting this area or timing order.

## Registration | packing buffers and propagating transitions

Freeze C-0126 controls, both output loads and the same mapped cells. Compare with bottom-up groups of eight consecutive sink pins, buffering each group including remainders and repeating to one root for nets above eight sinks. Require contraction, maximum fanout eight, exact C-0126 controls and no upper load violations. Predict at least 25 percent fewer added buffers in each design. Screen every D input and primary output with 40 ps ideal input and clock slew, CK-to-Q included. Independently maximize delay arrival and output transition over both polarities and every applicable input. Use bilinear tables, count any clamped input or load and withhold ranking if outside characterization. Predict packed R8 has higher maximum D arrival than packed R4 at both loads. Report primary output maximum separately. No setup, wiring, layout or clock claim.

C-0127 passes both buffer reduction gates and the structural register arrival prediction. Run python -m simulations.slew PATH_TO_LIB using C-0119 dependencies and python -m unittest simulations.test_slew simulations.test_buffer_tree simulations.test_load_screen simulations.test_cell_area. The transition screen includes register launch and supersedes the earlier fixed-slew screen for this comparison. It is not a clock estimate. Independent review confirmed buffer counts. A synthetic feedback fixture checks CK-to-Q, transition propagation and range flags. Trace the longest D cones and test whether the turnover handshake extends them before spending more area on timing repairs.

## Registration | turnover ablation and limiting register

Use C-0127 packed grouping and both loads. Reproduce R4 and R8 controls. Remap R8 with TURNOVER undefined, no other RTL change. Require C-0124 directed issue payloads with zero collisions in the ablation, pin contraction, no overloads, no clamped lookup and a complete maximum D path whose arc sum matches each envelope. Predict turnover R8 terminates at a packed storage D pin and disabling turnover lowers maximum D arrival by at least 10 percent at both loads. Reject independently. Report the intermittent DMA128 zero-offset cycle cost from C-0122 alongside area. Treat remapping as a confounder and trace one maximizing path per case without claiming sensitization.

C-0128 passes the endpoint and ablation predictions. Run python -m simulations.cone PATH_TO_LIB using C-0119 dependencies and python -m unittest simulations.test_slew simulations.test_buffer_tree simulations.test_load_screen simulations.test_cell_area. The receipt records one maximizing path per design and load, including the clock launch arc. The R8 turnover path has 17 arcs. Both R8 options remain slower than R4 in the D arrival screen. Test a registered input stage to separate the producer handshake from the storage update, charging payload, control and latency against both alternatives.

## Registration | single registered ingress

Freeze C-0128 controls and add a single 1024-bit plus valid elastic input register before non-turnover R8. No bypass, simultaneous drain and refill allowed. Require exact directed C-0124 issue payloads, zero storage collisions, reject overwrite under backpressure, C-0128 load and path checks, and reproduction of all three zero-offset intermittent DMA128 request cycle counts. Predict fewer request cycles than unmodified non-turnover R8, lower maximum D arrival than turnover R8 at both loads and separately higher equal-clock throughput per buffered area than R4. Reject each on any missed inequality. Keep clock and arithmetic validation open.
C-0129 passes the cycle and arrival predictions and rejects the R4 area-efficiency prediction. Run python -m simulations.ingress PATH_TO_LIB and python -m unittest simulations.test_ingress with C-0119 dependencies. Mode 2 in resident.cpp separates accepted transfers from stored transfers with one held beat. The test detected a synthesized mutation overwriting held data while stalled. The second mapping and request replay matched. Retain R4 as the reference. Expose the cycle, area and arrival tradeoffs in the processor dashboard before expanding the search.

## Engineering campaign closed

The owner froze P1 at d8638ba after C-0129. See [the closing report](docs/PHASE-II-CLOSE.md), [offline comparison](dashboard/processor/p1.html#close) and [Architecture Discovery II](docs/DISCOVERY-II.md). Later roadmap work supersedes previous next steps. No P1 variant is promoted to A2.
