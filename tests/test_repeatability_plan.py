import copy
import unittest

from benchmarks.plan_repeatability import plan_repeatability, reconcile_repeatability
from tests.test_benchmark_runner import valid_manifest


def paired_manifest():
    manifest = valid_manifest()
    manifest["protocol"]["warmup"] = 0
    pair = [row for row in manifest["commands"] if row["phase"] == "measurement"]
    for row in pair:
        row["argv"].remove("--no-warmup")
    other = copy.deepcopy(pair)
    for row in other:
        row["id"] += "-other"
        row["cell"] += "-other"
    manifest["commands"] = pair + other
    return manifest


class TestRepeatabilityPlan(unittest.TestCase):
    def test_reconciles_missing_partial_and_completed_processes(self):
        plan = plan_repeatability(paired_manifest(), 2)
        first, second = plan["blocks"]

        def capture(block, digest):
            return {"schema": "synapse-benchmark-run/0.2", "status": "complete",
                    "manifest_sha256": digest, "commands": [
                        {"id": invocation["invocation_id"], "cell": pair["cell"],
                         "backend": invocation["backend"], "phase": "measurement",
                         "status": "complete", "process_status": "complete", "returncode": 0}
                        for pair in block["pairs"] for invocation in pair["invocations"]]}

        summaries = {first["block_id"]: capture(first, "a" * 64)}
        report = reconcile_repeatability(plan, summaries)
        self.assertEqual([block["status"] for block in report["blocks"]],
                         ["process-complete", "missing"])
        summaries[second["block_id"]] = capture(second, "b" * 64)
        report = reconcile_repeatability(plan, summaries)
        self.assertEqual(report["status"], "process-complete")
        self.assertEqual(report["scientific_acceptance"], "unverified")
        raw = summaries[second["block_id"]]
        raw["manifest_sha256"] = "a" * 64
        self.assertEqual(reconcile_repeatability(plan, summaries)["status"], "partial")
        raw["manifest_sha256"] = "b" * 64
        raw["commands"].reverse()
        with self.assertRaises(ValueError):
            reconcile_repeatability(plan, summaries)
        raw["commands"].reverse()
        raw["commands"][-1].update(status="failed", returncode=1)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            reconcile_repeatability(plan, summaries)
        raw["status"] = "partial"
        self.assertEqual(reconcile_repeatability(plan, summaries)["status"], "partial")

    def test_orders_pairs_and_reverses_backend_for_each_cell(self):
        manifest = paired_manifest()
        original = copy.deepcopy(manifest)
        plan = plan_repeatability(manifest, 2)
        first, second = plan["blocks"]
        self.assertEqual([p["cell"] for p in first["pairs"]],
                         [p["cell"] for p in reversed(second["pairs"])])
        for pair_a, pair_b in zip(first["pairs"], reversed(second["pairs"])):
            self.assertNotEqual(pair_a["pair_id"], pair_b["pair_id"])
            self.assertEqual([p["backend"] for p in pair_a["invocations"]],
                             [p["backend"] for p in reversed(pair_b["invocations"])])
        self.assertEqual(manifest, original)
        self.assertNotIn("commands", plan)

    def test_rejects_nonadjacent_pairs(self):
        manifest = paired_manifest()
        rows = manifest["commands"]
        rows[1], rows[2] = rows[2], rows[1]
        with self.assertRaises(ValueError):
            plan_repeatability(manifest, 2)
