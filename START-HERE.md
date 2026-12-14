# SYNAPSE — local start

**Scalable Neural Architecture Program for System Exploration**  
Independent AI Hardware Architecture Discovery Laboratory.

Status: project bootstrap, no measured performance claims, no trained search policy, no hardware implementation. This repository was created from ResearchGraph at upstream commit `c5fb7d60469000b1b6222882eacb2380b08612d7` (tree `c87e3462834340c0bc9370d3d9aec818d10bb8f6`). The original template is deliberately intact until the first local initialization; its worked example is not SYNAPSE evidence.

## Quick start (Windows PowerShell or Linux shell)

```sh
git clone https://github.com/clickbytes/SYNAPSE.git
cd SYNAPSE
python synapse.py doctor
python synapse.py smoke
python synapse.py init
python research.py start
python research.py handoff
python build.py --check
python build.py --test
```

Use Python 3.10+ and Git. On Windows use `py -3` instead of `python` if necessary. No third-party Python packages, CUDA toolkit, model weights, paid API, or internet access are required for the SYNAPSE smoke test. Cloning and optional external software installation do require network access.

`init` calls the original `python init.py --fork` once from a clean clone of main. It creates the next free local version branch (normally version/0.1 for a fresh template repository), removes the inherited worked example, assigns project identity and regenerates framework views. It does not push, publish, or adopt the hypothesis. Review the uncommitted setup. For an already initialized clone use `python init.py` instead and resume normally. Do not initialize twice.

## Next: start the research, not a fictional benchmark

Read [project research charter](docs/SYNAPSE-RESEARCH.md), [draft hypothesis](docs/SYNAPSE-HYPOTHESIS.md), [roadmap](docs/SYNAPSE-ROADMAP.md), [benchmark protocol](docs/SYNAPSE-BENCHMARKS.md), and [initial agent prompt](docs/SYNAPSE-AGENT-START.md). Resolve the initial author formulation question and record its decision using ResearchGraph. Preregister the first experiment and commit the prediction before running measurements. Use the native framework to generate README.md and other reader views; do not hand-edit them.

A mathematical smoke test can also be run explicitly:
```sh
python synapse.py estimate --parameters-b 32 --bits 4 --bandwidth-gbs 256 --utilization 0.7
python -m unittest tests.test_synapse_bootstrap
```
This is a synthetic memory-only upper bound, not a measurement, forecast, or result about a real processor.

## First physical benchmark

See [benchmarks/README.md](benchmarks/README.md). Install or build a pinned llama.cpp revision with CPU and CUDA support and obtain a permitted local GGUF model; do not commit weights. Start with a model that fits in both RAM and available VRAM. Register the workload, model checksum, software revision, repetitions, warm-up, quality criteria, CPU/GPU settings, and stopping rules before collecting results. The intended initial workstation is a 16-core CPU, 128 GB RAM, and RTX 3070 Ti; discover the actual CPU, memory, GPU/VRAM, OS and driver rather than assuming them.

Large local data and outputs belong in ignored `dist/synapse/` and `external/`. Commit small reviewed manifests, summaries and checksums, not raw model files or millions of candidates.

## Boundaries

No internal clickbytes project is required. Do not modify the upstream research-boilerplate or publish a research release without explicit author approval. No claim of novelty or superiority is made here. Framework maintenance and upstream contributions are separate choices; preserve the pinned provenance in [docs/SYNAPSE-FRAMEWORK.md](docs/SYNAPSE-FRAMEWORK.md).
