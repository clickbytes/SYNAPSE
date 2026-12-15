import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.plan_cpu_memory_pilot import plan_cpu_memory_pilot


def manifest():
    return {"schema": "synapse-memory-manifest/0.1", "status": "preregistered",
            "iteration_id": "I-0001", "question_id": "Q-0001", "reference": {"collector_sha256": "a" * 64},
            "budget": {"max_allocation_bytes": 64, "max_read_bytes": 128, "max_output_bytes": 1024, "max_seconds": 1},
            "configurations": [{"configuration_id": "c%d" % i, "invocation_id": "i%d" % i,
                                "operation": "streaming", "boundary": "one pass", "read_bytes": size,
                                "write_bytes": 0, "expected_samples": 2, "position_checks": True,
                                "affinity": {"platform": "linux", "cpu": 2},
                                "provenance": {"kernel": "k", "device": "d", "placement": "p", "footprint": str(size)}}
                               for i, size in enumerate((16, 64, 64, 16))]}


class TestPlanCpuMemoryPilot(unittest.TestCase):
    def test_plan_and_rejections(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            def plan(data):
                path.write_text(json.dumps(data))
                return plan_cpu_memory_pilot(path)
            report = plan(manifest())
            self.assertEqual(report["aggregate_registered_timed_read_bytes"], 320)
            self.assertEqual([row["read_bytes_per_sample"] for row in report["rows"]], [16, 64, 64, 16])
            self.assertTrue(report["planning_only"])
            self.assertEqual(report["actual_order"], "unverified")
            for change in (lambda d: d["configurations"][2].update(read_bytes=16),
                           lambda d: d["configurations"][1]["affinity"].update(cpu=3),
                           lambda d: d["configurations"][1].pop("affinity"),
                           lambda d: d["configurations"][1].update(expected_samples=1),
                           lambda d: d["configurations"][1].update(position_checks=False),
                           lambda d: d["configurations"][1].update(boundary="other"),
                           lambda d: d["configurations"][1]["provenance"].update(kernel="other"),
                           lambda d: d["configurations"][1]["provenance"].update(compiler_options=["-O3"]),
                           lambda d: d["configurations"][2]["provenance"].update(footprint="other"),
                           lambda d: d["reference"].update(collector_sha256="bad"),
                           lambda d: d["budget"].update(max_seconds=0),
                           lambda d: d["configurations"][1].update(invocation_id="i0"),
                           lambda d: d["budget"].update(max_read_bytes=127)):
                data = manifest()
                change(data)
                with self.assertRaises(ValueError):
                    plan(data)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_text('{"schema":"a","schema":"b"}')
            with self.assertRaises(ValueError):
                plan_cpu_memory_pilot(path)
