# Coordinated readiness review

## Checked facts and permitted scope

At 22bc1a2 the runner uses the same [IQ] pattern for iteration_id and question_id, accepts any nonempty source revision and checks hashes of the executable and model before launch. The manifest is committed and the tree must be clean. This review concerns software readiness. No physical benchmark is authorized by this record.

## Assignments

- Coordinator owns records, benchmarks/run_frozen_matrix.py, benchmarks/README.md and integration.
- gpt-6-luna with high reasoning reviews the runner, analyzer and runner tests read-only, then reviews coordinator changes.
- gpt-6.1-terra with low reasoning audits the hour plan, README and configuration read-only. A later bounded assignment may own tests/test_benchmark_runner.py.
- User requested at most two workers with these model settings. No further agents are assigned.

## Acceptance criteria

Iteration identifiers must use I-NNNN and question identifiers Q-NNNN. The declared llama.cpp revision must be a full lowercase 40-character Git commit hash. This syntax requirement cannot prove binary provenance or source existence. Use synthetic fixtures for these checks, including swapped IDs and mutable revision names. Preserve the existing failure handling and evidence classification.

## Review outcome

Terra audited the proposal and implemented negative manifest tests. Luna independently confirmed typed ID and full source-hash validation, then found unenforced warm-up order and unchecked section types. Coordinator fixed both, with Terra adding tests. A full suite initially failed because generated views had not yet been refreshed after creating T-0004. Regeneration resolved that failure. Later checks cover the final changes.

T-0005 tracks post-run quality validation and source/build binding. Luna's standard-deviation consistency concern is also retained there. Process status complete remains distinct from accepting evidence, as documented in benchmarks/README.md. No physical result was generated. T-0001 and T-0002 retain the author decisions.

Final Luna review found no regression in the requested checks. Targeted tests passed 25 cases. The final full suite passed with 226 tests total and 3 skipped, followed by release self-test success. This is software validation only.
