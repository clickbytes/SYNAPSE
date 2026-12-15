# Reproduce the reference campaign

**Current limit.** Use offline replay only here. Physical commands below document earlier runs. They do not enforce the new 75 percent GPU ceiling or the eight-core CPU budget at 75 percent. See T-0008 before any hardware rerun. S3 stopped during 704 and is inconclusive. The S3 collection revision was 676c11a.

Run commands in PowerShell from a clean checkout of the project. The original workspace is an isolated Git worktree. Its parent is an ignored scratch directory. On another machine replace the parent paths consistently with a dedicated scratch directory. Never reuse an existing output directory for new observations.

## Audit without hardware

Use Python 3.10+, psutil for collection and NumPy (recorded Python 3.14.7 and NumPy 2.5.4). Install NumPy in an isolated environment if necessary. The replay verifies hashes, CPU journals, primitive grids, raw traces, placements, both endpoint logit vectors and fitted predictions. Trial files contain one excluded warmup followed by ten timed repetitions for initial training or five for fresh S2 pairs. See [the continuation](short.md) for the failed original coverage and scope change. ZIP members preserve original byte sequences.

```powershell
python research.py validate
python -m analysis.replay
python simulations/search.py ../repeat-search
python -m simulations.stress
python -m simulations.operations
python -m analysis.comparison
python analysis/dashboard.py
python -m unittest tests.test_mission
python build.py
python build.py --check
python build.py --test
```

Compare parsed population, best and rejected JSON to search/. Compare optimizer histories separately from wall times. The analysis uses a Level 0 overlap bound and Level 1 two-slot component queues. No cycle-level hardware validation is implied. See [registration](protocol.md), [freeze](freeze.md) and [the dashboard](../../dashboard/index.html). The source of the research paper is manuscript/. The build regenerates build/paper.md.

## Hardware identity and builds

Windows 10 build 19044, i5-12600K, six SMT P cores and four E cores. Four 32 GiB DIMMs reported at configured 3000 by WMI. Revision Ultra Performance policy. See ../inventory/host-*.json for topology, caches, instruction support, NUMA, SMBIOS, counters and toolchain. Verify your actual CPU mask before using this manifest. RTX 3070 Ti 8192 MiB WDDM driver 595.71 reported CUDA 13.2, distinct from toolkit 13.4.59. Use MSVC 19.44 x64, CMake and Ninja. No clock or firmware adjustments.

```powershell
python synapse.py doctor
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,ConfiguredClockSpeed
powercfg /getactivescheme
nvidia-smi
nvcc --version
g++ --version
git clone https://github.com/ggml-org/llama.cpp ../synapse/llama-cpp-source
git -C ../synapse/llama-cpp-source checkout --detach 9fcc40d3d4c42d8187e567243f840899985929e0
curl.exe -fLsS -o ../q.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf
Get-FileHash ../q.gguf
benchmarks\llama.cmd
benchmarks\hardware.cmd
g++ -O3 -std=c++17 -static benchmarks/memory_cpu_collect.cpp benchmarks/memory_read_once.cpp -o ../pilot.exe
g++ -O3 -march=native -fopenmp benchmarks/hierarchy.cpp -o ../hierarchy.exe
```

Qwen/Qwen3-4B-GGUF Q4_K_M, Apache-2.0 per S-0002/S-0003. Verify 2497280256 bytes and SHA256 7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5. The embedded GPT-2 vocabulary with qwen2 pretokenizer is bypassed. All 151936 logits at each endpoint are retained. The pinned gguf-py GGUFReader reports 36 blocks, width 2560, FFN 9728, 32 query and eight KV heads of dimension 128. Sum block tensor n_bytes for 2172248064 and twice the matrix n_elements for 7266631680 dense operations. The tied embedding has 319065600 bytes and the output norm 10240. See stress.py for a separate layout sensitivity without changing the registered model.

## Physical runs

Use an idle machine. Build hashes may change with paths and linker timestamps. Before any new pilot commit a new registration with the actual SHA256 and topology if different. Use LF bytes matching Git. Keep git status clean. The original manifest at 744640c was reused for replication at 41de7e4. Never alter raw receipts.

```powershell
python -m benchmarks.run_cpu_memory_pilot --manifest experiments/configurations/pilot.json --collector ../pilot.exe --output-dir dist/synapse/repeat
$dirs = (Get-ChildItem dist/synapse/repeat -Directory).FullName
python -m benchmarks.review_cpu_memory_pilot experiments/configurations/pilot.json @dirs --journal dist/synapse/repeat/journal.json > ../review.json
python -m benchmarks.summarize_cpu_memory_pilot ../review.json
cmd /c "..\hierarchy.exe > ..\hierarchy.jsonl"
cmd /c "..\device.exe > ..\device.jsonl"
python -m benchmarks.paired ../campaign gate
# First run at aa040ca. It stopped at 1152 on the original gate.
python -m benchmarks.paired ../campaign train
# For exact offline input use initial.zip extracted as ../campaign.
# Use the c37fca5 continuation on those four matched training pairs.
python -m simulations.reference ../campaign train
# First S2 collector c37fca5 rejected 576 before loading.
# Use 4ba2efa with the corrected guard and the same libraries.
# Preserve the failed 576 directory as failed576 before retrying.
python -m benchmarks.paired ../campaign/bridge gate
python -m benchmarks.paired ../campaign short-validation
python -m simulations.reference ../campaign validation
python -m benchmarks.paired ../campaign short-test
python -m simulations.reference ../campaign test
```

Run the following in a separate analysis checkout with the desired primitive JSONL files under experiments/mission. Preserve archived data.

```powershell
python -m analysis.metrics ../campaign
python -m analysis.dispersion ../campaign
python -m simulations.stress
python -m simulations.operations
python -m analysis.comparison
python analysis/dashboard.py
```

The inference launcher checks the pinned source tree, model, program and local libraries and records prelaunch telemetry. Every run waits for three consecutive checks with at least 4608 MiB free and less than 40% GPU utilization. This protects display headroom at start only. It cannot isolate concurrent desktop activity. Six CPU threads are unpinned. Use synchronized phase times only. CPU hides CUDA by design. GPU still uses the host for dispatch, input and logits. Energy attribution requires independent package and device integration with an idle control.

For descriptive 95% resampling intervals, analysis.dispersion resamples within a process 10000 times with seed 42. CPU primitives use ns and GPU primitives use event ms. Inference uses synchronized ms. Treat intervals as conditional dispersion under an exchangeability assumption. They omit between-run drift and cannot establish population confidence.

## Build transitions and evidence boundaries

Use the original registrations in as-run.zip for the exact hashes. Display copies correct only Windows text encoding and line endings. The replay verifies this transformation for both registered inputs. Use aa040ca for the original gate and collection. Use c37fca5 to compute the S2 fit and launch the initial continuation. Its 576 command fails before model load. Use 4ba2efa for the corrected guard. Recompile the harness only after preserving the original DLLs. Keep the failed receipt and use the registered bridge. Original and rebuilt CPU and GPU endpoint files at 128 agreed byte-for-byte per backend. The two collectors and all local DLLs are identified in quality.json. dependencies.txt lists PE imports from dumpbin. A PE import list cannot attest to the runtime resolution of system libraries.

For the new experiment use the same matched.exe and DLLs as S2. From the project root run python -m simulations.control ../controls --collect to execute, or omit --collect for an existing extracted controls directory. The raw controls archive includes each pre-target forecast. The short and control registrations govern any remeasurement. Use separate clean worktrees for commit-specific runs. Fresh compiler timestamps may change hashes, so new runs need new provenance. The two unmeasured launches before aa040ca were refused for insufficient VRAM. A separate CPU diagnostic with zero scored trials was excluded. The initial early link attempt preceded llama.lib availability and was repeated after the library finished. The original device executable hash is in C-0072. A later hardware.cmd invocation rebuilt that file after measurement.

Telemetry is optional. Run python -m benchmarks.monitor ../samples.csv in a second shell and create ../stop to finish. The two retained CSVs cover monitored processes, including initialization, warmup and a diagnostic. They do not label phase boundaries. CPU percent is relative to all logical processors. GPU fields are desktop-wide MiB, degrees C, MHz, W and percent. They cannot establish energy per token. The monitor used one-second polling with gaps. No process names, host IDs or model weights are required for replay.

Run python -m analysis.quality ../campaign to regenerate the pair ledger. Run python -m analysis.manifest only after intentional evidence packaging. It hashes binary archives exactly and text with LF normalization. Replay checks stored digests before calculations.
