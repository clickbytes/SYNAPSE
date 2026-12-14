# Framework provenance and contract

Upstream: https://github.com/clickbytes/research-boilerplate
Pinned main commit: c5fb7d60469000b1b6222882eacb2380b08612d7
Pinned root tree: c87e3462834340c0bc9370d3d9aec818d10bb8f6
Initial SYNAPSE template commit: 1d2ce14b6c8d27c69feba93ccd24f2af085e800c

The tree of the initial SYNAPSE commit matches the upstream tree exactly. This is a template-based independent repository, not a GitHub fork with shared history. Preserve the upstream SHA for later framework upgrades using the documented explicit --base workflow. Do not apply updates or contribute upstream without separate permission.

ResearchGraph owns scientific records, evidence, preregistration, publication, and handoffs. SYNAPSE owns domain simulation, measurement, search, validation and physical constraints. Do not modify the framework to add a record for every candidate. Keep domain code outside tools/ and templates/. Use native IDs and generated views; never invent ID numbers or hand-edit generated files.

Two loops: one scientific iteration answers one question and can contain many candidate evaluations; a candidate evaluation is a row in a structured dataset, not a research iteration, release or Markdown claim.

Deterministic fixtures may use reproduction.json with trusted explicit argv and checksums. Physical timing/energy outputs are stochastic: retain immutable raw results and validate new runs using preregistered statistical tolerances, not exact hashes of elapsed time. The existing reproduction runner can reproduce deterministic analysis of recorded data; it does not prove a benchmark can be repeated or validate a physical model. Never mark a hardware result reproduced because a summary file was regenerated.
