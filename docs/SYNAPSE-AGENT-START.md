# Initial prompt for a local research agent

**Current direction (v0.8 review branch).** Start with [the local continuation brief](NEXT-AGENT-0.8.md). Read [cost and placement results](COST.md), [grouped prefill](BLOCKED-ATTENTION.md), [resource floors](RESOURCE-FLOOR.md) and [projection pipeline](PROJECTION-PIPELINE.md). I-0009 rejects its primary near-KV median gain and remains open for physical cost; keep strong central and wider central controls. Q-0049 is the proposed next question: bypass full decoded SRAM via a legal packed block stream/FIFO with ordered accuracy and paid service. Q-0050 is physical mapping/calibration after that, T-0011 author choice, T-0008 binding. No A2 selection; no GPU or fresh downloads. Resume the *existing* version/0.8 branch, not main or a new version.

**Previous direction.** Read [adaptive resumption and KV placement](REJOIN.md). Preserve T-0008. Q-0048 asks when the cost of shared or dedicated arithmetic is justified.

**Previous direction.** Read [four private streams](SHARING.md). Keep T-0008 binding. Q-0046 asks when adaptive interruption can retain shared weight service.

**Previous direction.** Read [all-position fidelity and stack service](POSITIONS.md). Keep T-0008 binding. Q-0045 asks whether sharing model reads can protect interactive latency. Preserve the C-0087 to C-0091 baselines.

**Previous direction.** Read [fanout and arithmetic](FANOUT.md). Preserve T-0008. Compare routed fanout and physical accumulation cost before A2.

**Previous direction.** Read [the routing and energy report](ROUTES.md). Audit multicast cost and precision before A2. T-0008 remains binding.

**Earlier direction.** Read [Discovery III](DISCOVERY-III.md). I-0003 rejected paid adaptation. Isolate the last-layer FP32 misses before promotion. Preserve T-0008.

**Previous direction.** Read [Architecture Discovery II](DISCOVERY-II.md) and [the Phase II close](PHASE-II-CLOSE.md). P1 is frozen at d8638ba. T-0010 supersedes earlier optimization priorities. T-0008 still governs hardware work. Earlier instructions below retain historical context.

Read AGENTS.md first. This repository is SYNAPSE, an independent research programme using ResearchGraph. Read START-HERE.md and docs/SYNAPSE-{RESEARCH,HYPOTHESIS,ROADMAP,BENCHMARKS,FRAMEWORK}.md. Do not load unrelated repositories or assume active memory or reinforcement learning must win.

1. Inspect git status and origin. Run python synapse.py doctor and smoke. If this is the clean, unnamed template checkout, run python synapse.py init exactly once; otherwise run python init.py. Check the actual version branch and the framework output; never initialize twice. Run python research.py start and handoff, python build.py --check and python build.py --test. Report failures without masking exit codes. Install no optional software without a reason.
2. Use the draft hypothesis as proposal. The existing initial formulation task/question belongs to the author; confirm exact scope, primary endpoints and falsifiers, then create assumption/conjecture records with native research.py new, record an adoption decision, link the question, and update the hypothesis source and manuscript. Never invent IDs, observations or conclusions. Use ResearchGraph CLI and docs/RECORDS.md for schema/status; regenerate views with build.py.
3. Propose the first physical CPU/GPU baseline question, record its closure criterion, create a native iteration on the open version branch, and freeze the prediction/method/manifest. Commit setup and then the preregistration before executing the experiment. No external publication, no release tag, no upstream edits. Resolve framework maintenance consent separately.
4. Implement only what M01 needs: discover local hardware, install or locate a pinned llama.cpp CPU/CUDA benchmark if approved, choose a legal local model small enough to fit both devices, run the exact same workload and retain raw data. Missing GPU, model, power meter or other data is a blocker/capability gap, not an excuse to fill fabricated numbers. Do not auto-download weights or execute prolonged jobs without an agreed budget.
5. Next build L0 analytical and L1 calibration models. Use existing simulators as candidates; reproduce an external case before depending on its numbers. Keep deterministic tests, independent held-out measurements, uncertainty and evidence classes. Start random search before RL. Include all negative/inconclusive results.
6. Maintain the dependency roadmap and use small bounded packets for additional agents. At handoff record significant findings, exact commands, revisions/checksums, limitations and the next actionable question. End each report with promising directions, rejected/unsupported directions, and actual evidence status.

Use English in files, Polish when explaining to the author. Work only in this repo. Do not create a research release until the author approves it and native checks pass. No other clickbytes repo is required.
