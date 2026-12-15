import copy
import unittest

from benchmarks.analyze_memory_trial import analyze_memory_trial
from benchmarks.summarize_cpu_memory_pilot import summarize_cpu_memory_pilot


def review():
    digest = "a" * 64
    slots = []
    for i, size in enumerate((16, 64, 64, 16)):
        config, invocation = "c%d" % i, "i%d" % i
        trial = {"schema": "synapse-memory-trial/0.1", "manifest_sha256": digest,
                 "configuration_id": config, "invocation_id": invocation, "boundary": "one pass",
                 "operation": "streaming", "read_bytes": size, "write_bytes": 0, "expected_samples": 2,
                 "process_status": "complete", "samples": [{"index": n, "elapsed_seconds": n,
                                                               "correctness_status": "pass"} for n in (1, 2)]}
        capture = {"classification": "complete", "manifest_sha256": digest, "configuration_id": config,
                   "invocation_id": invocation, "analysis": analyze_memory_trial(trial)}
        slots.append({"slot": i + 1, "configuration_id": config, "invocation_id": invocation,
                      "status": "complete", "journal_status": "returned", "read_bytes_per_sample": size,
                      "expected_samples": 2, "captures": [capture]})
    return {"schema": "synapse-cpu-memory-pilot-review/0.1", "manifest_sha256": digest,
            "paired_comparison_eligible": True, "order_status": "journal_consistent", "unmatched_captures": [], "slots": slots}


class TestSummarizeCpuMemoryPilot(unittest.TestCase):
    def test_pairs_and_ineligible(self):
        data = review()
        result = summarize_cpu_memory_pilot(data)
        self.assertEqual([(x["small_slot"], x["large_slot"]) for x in result["comparisons"]], [(1, 2), (4, 3)])
        self.assertEqual(result["comparisons"][0]["small_over_large"], 0.25)
        data["paired_comparison_eligible"] = False
        self.assertEqual(summarize_cpu_memory_pilot(data)["comparisons"], [])

    def test_inconsistent_reports_are_rejected(self):
        for mutate in (lambda d: d["slots"][0].update(read_bytes_per_sample=128),
                       lambda d: d["slots"][0].update(status="partial"),
                       lambda d: d["slots"][0]["captures"][0].update(invocation_id="wrong"),
                       lambda d: d["slots"][0]["captures"][0]["analysis"]["summary"].update(median=999),
                       lambda d: d["slots"][0]["captures"][0]["analysis"]["samples"][0]["result"].update(read_gb_per_second=0),
                       lambda d: d["unmatched_captures"].append({})):
            data = copy.deepcopy(review())
            mutate(data)
            with self.assertRaises(ValueError):
                summarize_cpu_memory_pilot(data)

    def test_unrepresentable_ratio_is_not_emitted(self):
        data = review()
        for index, value in ((0, 1e308), (1, 1e-308)):
            analysis = data["slots"][index]["captures"][0]["analysis"]
            for sample in analysis["samples"]:
                sample["result"].update(read_gb_per_second=value, combined_gb_per_second=value)
            analysis["summary"].update(min=value, max=value, median=value)
        result = summarize_cpu_memory_pilot(data)
        self.assertEqual(result["comparisons"], [])
        self.assertIn("represented", result["reason"])
