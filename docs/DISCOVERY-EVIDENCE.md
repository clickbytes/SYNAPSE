# Discovery II evidence guide

Start with the [offline architecture explorer](../dashboard/processor/discovery.html) and the [frozen P1 controls](../dashboard/processor/p1.html#close). Open the HTML files from a local checkout in a browser with JavaScript enabled. Both pages embed their data. No model, server, GPU or network is required to inspect them.

**Decision at 6d56628.** Retain both memory-local layouts for complete-layer tests. No A2 selection. At 1,152 positions and two requests, changing only the shared link width reversed their cycle order. These are batch cycles for attention and output projection in layer zero. They cannot be converted into full-model tokens/s.

| Link bytes/cycle | Row layout 110011 | Column layout 111011 | Lower cycle count |
|---:|---:|---:|---|
| 32 | 189,361 | 188,636 | Columns |
| 128 | 181,909 | 183,484 | Rows |

Both read or wrote 24,788,992 backing bytes in each case. The row layout transferred 364,544 link bytes and the column layout transferred 233,472. Lower link traffic alone did not determine latency.

## Which record answers which question?

| Question | Authority and scope |
|---|---|
| What exactly was frozen? | [Phase II close](PHASE-II-CLOSE.md) and [P1 history](../PHASE.md). Processor code at d8638ba, closure at f3c6818. R4 and R8 remain available. |
| What was promised before comparison? | [Discovery protocol](DISCOVERY-II.md), initial registration c767686, resource correction a0b71b7, validation registration da0c7af. |
| Why do some early numbers differ? | [Pilot](../experiments/discovery/pilot.json) lacks costs for fallback, separate pipeline stages and hub storage. Preserve it as superseded evidence. Use the corrected comparison for rankings. |
| Which components ran numerically? | [Numerical receipt](../experiments/discovery/numeric.json) with [FP64 reference and decompositions](../simulations/discovery_numeric.py). Four successive prefixes from one sequence. The output projections share weight decoding in this check. |
| How are seven families represented? | [Preset configurations](../experiments/discovery/genome.json) and [event scheduler](../simulations/discovery_engine.py). The P1 preset is a simplified control. P1 implementation timings belong to the separate frozen campaign. |
| Where are individual cases? | [Comparison](../experiments/discovery/comparison.json) contains 7 presets by 3 contexts by 2 request counts by 2 link widths. [C-0130](../claims/C-0130.md) covers the registered gates. |
| Was search better than chance? | [Search histories](../experiments/discovery/search.json) and [optimizer](../simulations/discovery_search.py). Both methods found four frontier members in total across three runs, counting repeat hits across seeds. Three seeds do not establish superiority. |
| Did the shortlist transfer? | [Validation](../experiments/discovery/validation.json) and [C-0131](../claims/C-0131.md). 36 genomes by 10 resource settings by 2 link widths. One held-out workload shape. The native [C++ schedules](../simulations/owners.cpp) use the four archived snapshots separately. |
| What was measured on hardware? | [Historical CPU/GPU results](../experiments/mission/comparison.md), [failed calibration](../claims/C-0077.md) and [endpoint discrepancy](../claims/C-0080.md). The physical workload and precision differ. [T-0008](../tasks/T-0008.md) remains binding. |

## Read a genome and a trace

Read bits from left to right as KV-side execution, weight-side execution, column sharding, streaming, request contexts and tile reuse. A one enables the mechanism. Columns are required for streaming and contexts for reuse. The two shortlist entries differ only in bit three. The presets are seven examples of 36 legal combinations.

In the explorer, choose the workload first and select a family in the table. The trace shows eight events each from dispatch, the first weight fetch and completion. To inspect every event for one scenario, run this from the repository root.

~~~python
from simulations.discovery_engine import FAMILIES, simulate
batch = simulate(FAMILIES["P6"], 4096, 1, 128, full=True)
assert len(batch["events"]) == batch["operations"]
for event in batch["events"][:5]:
    print(event)
~~~

Times use half-open cycle intervals. Events on different resources can overlap. The wait sum counts simultaneous waiting separately. Utilization divides useful MACs by all installed lane cycles. Link busy time includes startup. Backing includes reads and writes. Local, link, control and backing bytes describe different interfaces and can include the same data. The per-scenario Pareto flag minimizes cycles, backing bytes and link bytes. The search frontier instead minimizes their sums over the twelve selection scenarios. No cost, area or power is hidden in these three objectives.

## Read-only replay

Run from the root of a clean checkout. Use a shell limited to the shared six logical processors and set BLAS to one thread. In PowerShell, these settings affect only this shell and its children. The mask assumes processors 0 through 5 are available.

~~~powershell
(Get-Process -Id $PID).ProcessorAffinity = 63
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python research.py handoff
python build.py --check
python -m unittest simulations.test_discovery_engine simulations.test_discovery_numeric simulations.test_discovery_search simulations.test_discovery_validation
~~~

The tests use NumPy. The following Python block checks the scheduled data, search histories and holdout without the GGUF file. It does not write experiment outputs. Run with assertions enabled. The comparison excludes the timing field because it measures host execution cost.

~~~python
from dataclasses import asdict
import json
from simulations import discovery_engine as engine
from simulations import discovery_search, discovery_validation, discovery_view

def read(name):
    return json.loads((engine.ROOT / (name + ".json")).read_text())

assert read("genome") == {
    "resources": asdict(engine.HW),
    "families": {k: asdict(v) for k, v in engine.FAMILIES.items()},
}
assert engine.comparison() == read("comparison")
expected, actual = read("search"), discovery_search.run()
for result in (expected, actual):
    del result["timing"]
assert expected == actual
assert discovery_validation.holdout() == read("validation")["cases"]
assert discovery_view.render() == (engine.ROOT.parents[1] / "dashboard/processor/discovery.html").read_text(encoding="utf8")
print("Matched comparison, search, validation and dashboard")
~~~

For the additional numerical replay, use NumPy, gguf 0.19.0 and g++ with C++20. Use the local Qwen3-4B Q4_K_M model and online trace matching the SHA-256 values in numeric.json. See the [trace generation instructions](DISCOVERY-II.md#reproduce) for a fresh trace directory. Update the path below if needed. The native replay compiles and stages data in a temporary directory. Keep model weights, raw traces and temporary outputs outside version control.

~~~python
from pathlib import Path
from simulations.discovery_numeric import run
from simulations.discovery_validation import native

trace = Path("dist/new-online/trace.f32")
model = Path("dist/q.gguf")
numeric = run(trace, model)
assert len(numeric["errors"]) == 8
assert all(v["misses"] == 0 for v in numeric["errors"].values())
results = native(trace, model)
assert len(results) == 2
for i, row in enumerate(results):
    assert row["accounted"] and row["error"]["misses"] == 0
    assert row["error"]["values"] == 10240
    assert row["partial_bytes"] == i * 327680
print("Passed numerical gates for all decompositions and both native schedules")
~~~

Agreement is tolerance-based. The native paths use an independent C++ decoder against the NumPy reference. They do not execute a 1,152-position numerical workload. Use an isolated copy for generator commands that write archived paths.

## Next decision

[T-0010](../tasks/T-0010.md) owns the next comparison. Add Q/K/V generation and residual consumers before ranking complete layers. Reserve new validation shapes before selection. The existing 1,152-position case has already been inspected. Energy, physical feasibility, full-model execution of competing families and comparable device rates remain open.
