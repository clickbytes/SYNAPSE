# Interruptible background service and mixed-position replay

I-0007 supplement. Freeze after the initial service screen (11/16 simultaneous guarded wins and 3/16 at the early late arrival). No timed interrupts or mixed-age executions inspected yet. Keep all original results. T-0008 remains binding.

## Timing

Use the same eight-row matched organizations, controller, three-token streams and fixed resources as SHARING-PROTOCOL.md at nominal control. Keep the two late-arrival scenarios with identical arrival times to the primary screen. Separately reserve two new transfer checks with I at 5/8 and 13/8 of isolated position-zero time. Run the new checks only after freezing the implementation and reporting the original late comparisons. No fitting.

Compare guarded admission with and without resumption. Charge a serial scan of 151936 FP32 logits per request after the head in both variants, one local read and one comparison per word at 128 bytes and 128 comparisons per cycle respectively, each stage rounded and charged in series. This bounds one possible greedy-selection cost left implicit in the original P1 timing. Instrumentation stays outside the model. Account for all scan bytes.

Partition each background pass after every 1, 4, 12 or 36 complete layers, plus a separate final head. Check the arrival queue at each such boundary including immediately before the head. Poll costs 32 cycles. No poll is required on a completed pass. Permit a single suspension when I becomes ready. I then runs alone for its three positions before resuming the interrupted group. Control and register storage remain resident, with a saved PC and lane mask in the existing descriptors. No partial matrix is interrupted. Charge 64 bytes per background descriptor in each direction and 256, 4096 or 65536 cycles per direction plus descriptor service on the local port. Use 4096 as nominal. Do not mix the suspended group with I. Baseline uses the original guarded scheduler plus the same logit scan. Charge the scan in duration estimates and the isolated reference. Boundaries must sum exactly to the whole pass before extra overheads. Check work conservation and delay accounting.

Primary comparison at four-layer boundaries and nominal switch cost. Predict strictly lower I time to first token on at least half the 32 original late cases with at most 5% makespan increase against the noninterruptible guarded version in those cases. A tie in latency does not count. Report protected intervals against isolated priority and other adverse changes separately. Reapply the same criterion to transfer cases. This tests blocking, not physical interrupt cost or long-context throughput.

## Native controls

Reuse the unchanged P1 kernels in a separate C++20 interpreter for scheduled fragments. Execute a mixed-age plan from the simultaneous 8 B/cycle packed guarded case, and the original quarter-delay 32 B/cycle packed four-layer boundary case with nominal cost. Compare every saved layer-zero probe and final logit to the archived isolated FP32 words via per-tensor SHA-256. Require exact agreement, private greedy feedback and complete coverage of all 697 instructions per token per request. Reconcile model and KV payloads. A mismatch rejects that mapping. No claim about physical preemption, elapsed time or unsampled schedules.

The lead owns service partitioning, orchestration, review and records. Gold implements the scheduled C++ interpreter. View reviews event scheduling separately.
