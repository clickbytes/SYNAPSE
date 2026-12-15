# v0.8 review checkpoint — validation and limitations

2026-12-15. Draft PR [#8](https://github.com/clickbytes/SYNAPSE/pull/8), branch version/0.8. No release or merge. I-0009 and Q-0048 remain open. Local connector checkout is a materialization of pinned source objects, not a fully fetched native Git clone. GitHub connector published the new objects, verified their hashes and advanced the branch non-forcibly at each checkpoint. The full remote tree retains the original history/evidence.

## Executed locally, CPU-only

- All four full deterministic study replays (`cost_receipts --check`, `blocked_study --check`, `resource_floor --check`, `projection_pipeline --check`) reproduced their complete receipts. Separate archive digest verification matches 4/4 raw files and registered source hashes.
- Eight focused unittest cases for cost_engine and blocked_attention pass.
- Native synthetic grouped attention and direct packed projection probes reproduced their receipts. No new model execution or timing/physical benchmarks.
- Every source/checkpoint uses native `python build.py --check` unfiltered. It refuses locally because six evidence path references point to three very large prior mission archives not materialized in this connector checkout: controls.zip, initial.zip, paired.zip. Their unchanged binary object paths/hashes are present in the pinned remote tree. A separate local comparison restricted to verified remote-missing paths reports no other validation or generated-output errors: 278 records, 16 checks. No change was made to the repository validator, no fake evidence archive or skipped release check.
- `python build.py --test` locally ran the validator/tools suite: 341 tests, 5 failures, 3 errors, 3 skipped. This is **not a passing full local suite**. Archive misses also cause refusal of draft/field-edit validation; three additional missing inherited fixtures are experiments/configurations/llama-baseline.example.json, experiments/mission/search/population.json and experiments/inventory/host-windows-topology-2026-12-15.json. All three are confirmed readable on the remote branch. The five failed validator/draft tests touch the incomplete checkout. Do not mask the failures or modify release gates. Re-run all native suites on a true full clone.

## Full-checkout GitHub CI

At the checkpoint before this note, CI is completed successfully through commit [9cb9c6bf](https://github.com/clickbytes/SYNAPSE/actions/runs/49660545668) (final pipeline receipt), including prior registrations and results. The subsequent formal-record, native microprobe and handoff commits have queued/running CI. The latest status is in [PR checks](https://github.com/clickbytes/SYNAPSE/pull/8/checks). A push to a draft branch does not release the project. Verify latest full CI and author approval before release. No claims of physical area, clock, joules, acoustic or thermal improvement.

## Resume

[Local next-agent brief](NEXT-AGENT-0.8.md), C-0154–C-0164, D-0003, Q-0049, Q-0050 and T-0011. T-0008 binding. A failed physical mapping, unavailable tooling or inability to match quality must remain an explicit blocker, not become a simulated victory.
