# SYNAPSE simulation model

Scope: derive physically constrained performance bounds for inference and progress to independently calibrated models. No completed simulator or validated architecture exists yet.

Start with the standard-library reference function in ../../synapse.py (`estimate`): dense batch-1 decode, one full read of packed weights per output token, decimal GB, chosen sustainable bandwidth utilization. It omits KV cache, metadata, compute limits, latency, host overhead, interconnect and quality. It is an upper bound *only for the stated memory traffic model*, not a universal bound on alternative architectures. The smoke fixture checks arithmetic, not hardware.

Start the calibrated model work from accepted physical reference evidence. Define L0 traffic and compute bounds at declared interfaces and check them against synthetic fixtures. Then reproduce a pinned external simulator case and compare separate held-out physical traces before using the model to evaluate a design space. The typed genome follows those stages so its range and compatibility rules can use independently checked inputs. Add queue, memory and interconnect detail where the selected question needs greater fidelity. Adapt existing tools where their assumptions and outputs fit the question. [Dependency roadmap](../../docs/SYNAPSE-ROADMAP.md)

Document each model's question, inputs, units, command, sources and checks. Retain uncertainty and residuals under the conditions used for calibration and validation. A calibrated CPU or GPU model addresses the measured references. Feasibility for a new architecture requires separate physical evidence.
