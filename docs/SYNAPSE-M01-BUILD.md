# Candidate Windows build provenance runbook

**Proposal only.** This candidate revision is not selected. Do not obtain source, install tools, configure, build or run a benchmark under this document alone. The author must first choose the question, model, build path and resource caps under [T-0001](../tasks/T-0001.md) and [T-0002](../tasks/T-0002.md). Any setup is distinct from physical preflight and measurement, which require the separate prediction and manifest commits described in the [preflight draft](SYNAPSE-M01-PREFLIGHT.md).

## Candidate and prerequisites

The 2026-12-15 workstation inventory found CUDA 13.4, CMake and Ninja on PATH. The ordinary shell did not resolve `cl.exe`. A read-only `vswhere` query requiring the x86/x64 C++ tools component returned complete installations of Visual Studio Enterprise 2026 and Community 2022. The Enterprise x64 Developer PowerShell subsequently provided `cl.exe` to `nvcc` for the metadata probe below. Repeat those checks for the selected llama.cpp toolchain.

Invoking the installed x64 compilers directly with `/Bv` reported 19.44.35229 for Community 2022 and 19.51.36260 for Enterprise 2026. Both invocations ended with D8003 because no input file was supplied. The local CUDA 13.4 `include/crt/host_config.h` rejects MSVC values below 1920 or at least 1960. The reported compiler versions fall inside that nominal range.

The candidate is `9fcc40d3d4c42d8187e567243f840899985929e0`. The [pinned build instructions](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/docs/build.md) describe CMake and CUDA configuration; the [pinned CMake options](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/CMakeLists.txt#L116-L125) expose the options below. This runbook is untested on this host.

The [2026-12-14 toolchain inventory](../experiments/inventory/host-toolchain-2026-12-14.json) records the ordinary PATH. Before proceeding, record the actual CUDA toolkit, supported Windows host compiler and architecture, their versions and paths, and the compiler environment selected for CMake. Verify compatibility against the exact toolkit's own documentation. Acquisition and setup require the author's approved path and budget.

## CUDA metadata probe

The [2026-12-15 capture](../experiments/inventory/host-cuda-2026-12-15.json) preserves the source and executable hashes, compiler arguments and raw output. `nvcc` 13.4.59 built the host-side metadata probe without an unsupported-compiler override in the Visual Studio 2026 x64 Developer PowerShell. The probe enumerated one RTX 3070 Ti at compute capability 8.6. Masking the GPU in the child process produced a structured `cudaGetDeviceCount` error and a nonzero exit.

The driver-supported CUDA version and reported runtime both returned 13.2, while `CUDART_VERSION` identified headers from 13.4. The display driver package version reported separately was 595.71. NVIDIA documents that CUDA 13 on Windows can report the runtime bundled with the display driver. The captured call only establishes successful metadata enumeration. The selected llama.cpp binary, its loaded libraries and CUDA execution remain to be verified. [CUDA version management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART____VERSION.html)

## Source and configuration checks

The local Windows Kits Include directory contains SDK 10.0.26100.0. Treat directory presence as inventory. Record the SDK actually selected by the activated compiler environment and CMake in the build evidence.

Run configure and build in the same x64 Visual Studio Developer PowerShell for the chosen installation or use an explicitly reviewed toolchain file. Before configuration, record the resolved paths from Get-Command for cl.exe, link.exe, nvcc.exe, cmake.exe and ninja.exe. Record the selected VCToolsInstallDir, WindowsSdkDir and WindowsSDKVersion and the compiler and nvcc version output. Cross-check them against the CMake cache afterward. A missing command or SDK stops this proposed build procedure.

After authorization, use a dedicated checkout and a fresh build directory outside the source tree. The following PowerShell commands are a proposed sequence, not commands already run. Set the two paths to author-approved locations. Obtain the source only by the approved method; then inspect it before configuration:

```powershell
$synapseSource = '<approved absolute source checkout>'
$synapseBuild = '<new absolute build directory outside checkout>'
git -C $synapseSource rev-parse --verify HEAD
git -C $synapseSource status --porcelain=v1 --untracked-files=all
git -C $synapseSource submodule status --recursive
```

Require the full HEAD to equal the candidate exactly and the checkout, including relevant submodules and untracked files, to be clean. Inspect submodule status and provenance if applicable; missing, modified or unexpected content blocks the build. Retain the output, source origin and acquisition record. Do not use the example paths literally. Confirm `$synapseBuild` is new and external; do not remove or overwrite an existing directory. Select a verified compatible compiler environment before the following proposed configuration:

```powershell
cmake -S $synapseSource -B $synapseBuild -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON `
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF `
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CONNECT=OFF `
  -DLLAMA_BUILD_COMMIT=9fcc40d3d4c42d8187e567243f840899985929e0
cmake --build $synapseBuild --target llama-bench --config Release
```

Stop on any nonzero exit, missing target, unexpected download, unsupported compiler or configuration warning that prevents confirming the requested options. Disabling named optional targets and downloads is not proof that no build dependency can access the network; review the actual configure/build behavior and approved network conditions. Preserve complete logs, exit codes, CMake cache, generated build metadata, compiler and linker command records, environment and dependency versions. Confirm the selected host compiler, CUDA toolkit and GPU architecture from the generated configuration and logs; revise and preregister the exact configuration if the proposal is unsuitable.

## Binding the output to the build

Retain an inventory JSON array of build-relative `path` and lowercase `sha256` objects for the executable and packaged libraries. Check the bytes with `python -m benchmarks.verify_build_files BUILD_ROOT INVENTORY.json`. Preserve the report and the exact inventory bytes alongside the build records. A successful report covers the listed files on disk. Check the loaded module set separately during the registered preflight.

To require the packaged-file check at launch, include that nonempty list in the committed manifest as `reference.packaged_build_files`, with paths relative to the resolved benchmark executable's directory. The runner always checks the executable SHA-256 separately. A packaged-file mismatch stops before any benchmark command starts. The run inventory retains the check report when launch proceeds. Older manifests without the field still work and do not request the package check.

At this candidate revision [build-info.cmake](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/cmake/build-info.cmake#L16-L27) normally obtains a short Git hash, while the [root CMake file](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/CMakeLists.txt#L133-L143) permits an explicit `LLAMA_BUILD_COMMIT`. The [generated template](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/common/build-info.cpp.in#L4-L15) returns that value through `llama_commit`; [llama-bench uses it](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/tools/llama-bench/llama-bench.cpp#L1629-L1630). The override is a supplied label, not independent proof of source identity or an untampered binary. Inspect and retain the generated `common/build-info.cpp`; compare its full label with the independently recorded clean checkout and build records.

Locate the built executable and record its full SHA-256. After approved setup, capture stdout, stderr and exit status from `& $synapseBench --version` and `& $synapseBench --help` using the executable's absolute path. At the pinned revision `--version` reports the configured commit and `--help` prints usage. Both take the argument parser's exit path before model loading, after backend loading. [Pinned main](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/tools/llama-bench/llama-bench.cpp#L2141), [pinned parser](https://github.com/ggml-org/llama.cpp/blob/9fcc40d3d4c42d8187e567243f840899985929e0/tools/llama-bench/llama-bench.cpp#L491)

Inventory and hash the observed startup DLLs. Establish the loaded module set during the registered preflight workload as a separate observation, with paths, versions, coverage and collection method. Static imports and help/version runs can miss later-loaded dependencies. If the actual workload set remains incomplete, record that limitation. Recheck source cleanliness and executable/dependency hashes after the build and immediately before authorized use.

If the output instead contains a shortened commit, retain the exact prefix and resolve it unambiguously to the recorded full commit in the actual checkout; preserve the commands and results. Prefix resolution and a matching full label still do not prove the binary was built from that source. The current capture verifier treats a matching prefix as unresolved. Do not silently substitute a different build or relax this rule.

Before a benchmark, independently review the source identity, clean state, build inputs and logs, generated metadata, executable and loaded dependency hashes, exact CLI behavior, model hash and all preregistered preflight gates. Any missing or contradictory evidence leaves build provenance unverified. No fixed-token, placement, VRAM or throughput result is established by this runbook.
