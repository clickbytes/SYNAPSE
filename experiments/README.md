# Experiment contract

Manifests are versioned, frozen before runs, and linked from native ResearchGraph iterations. A candidate evaluation is not a research record. Use canonical JSON and SHA-256 for immutable configurations. Candidate datasets may later use Parquet and DuckDB; store raw large outputs under ignored dist/synapse/ or approved external storage.

Required fields: manifest/schema version, native iteration/question IDs, prediction/criteria, input/source/code revisions and hashes, workload/model/precision, backend/hardware details, command argv, seed(s), repetitions, fidelity, optimizer budget, allowed constraints, measurement boundaries and missing-data policy. Every run has status, evidence class, timestamps, artifact references/checksums, failures and uncertainty. Record host environment separately from architecture under test. Never place private paths, credentials, or model weights into public records.

See configurations/llama-baseline.example.json for an explicitly incomplete planning fixture. It is not a preregistration and must not be executed as-is. Complete and commit a new manifest after the author decides the first question.
