import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.review_cpu_memory_run import review_runs


def fixture(root, process_status="complete"):
    config = {"configuration_id": "cpu", "invocation_id": "one", "operation": "streaming",
              "boundary": "one pass", "read_bytes": 24, "write_bytes": 0, "expected_samples": 1,
              "provenance": {"kernel": "synthetic", "device": "synthetic", "footprint": "24", "placement": "unknown"}}
    manifest = json.dumps({"schema": "synapse-memory-manifest/0.1", "status": "preregistered",
                           "budget": {"max_output_bytes": 1024}, "reference": {"collector_sha256": "a" * 64},
                           "configurations": [config]}).encode()
    checksum = str(sum(i ^ 0x9e3779b97f4a7c15 for i in range(3)) % (1 << 64))
    stdout = json.dumps({"schema": "synapse-memory-cpu-raw/draft", "elements": 3,
                         "process_status": "complete", "declared_read_bytes_per_sample": 24,
                         "requested_samples": 1, "expected_checksum": checksum,
                         "samples": [{"index": 1, "elapsed_seconds": 1, "checksum": checksum, "checksum_matches": True}]}).encode()
    (root / "manifest.json").write_bytes(manifest)
    for name, data in (("stdout", stdout), ("stderr", b"")):
        (root / (name + ".txt")).write_bytes(data)
    def metadata(name, data):
        return {"stored": True, "path": name + ".txt", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    run = {"schema": "synapse-cpu-memory-run/0.1", "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
           "collector_sha256": "a" * 64, "configuration_id": "cpu", "invocation_id": "one",
           "status": "complete" if process_status == "complete" else "partial", "process_status": process_status,
           "returncode": 0 if process_status == "complete" else None,
           "stdout": metadata("stdout", stdout), "stderr": metadata("stderr", b"")}
    (root / "run.json").write_text(json.dumps(run))


class TestReviewCpuMemoryRun(unittest.TestCase):
    def test_complete_partial_and_tampered_are_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder) / str(i) for i in range(3)]
            for root in roots:
                root.mkdir()
            fixture(roots[0])
            fixture(roots[1], "timed_out")
            fixture(roots[2])
            (roots[2] / "stdout.txt").write_bytes(b"tampered")
            report = review_runs(roots)
            self.assertEqual(report["counts"], {"complete": 1, "partial": 1, "invalid": 1})
            self.assertEqual(report["scientific_acceptance"], "unverified")
            self.assertEqual(report["repeated_invocations"][0]["attempt_count"], 2)

    def test_over_budget_capture_is_partial(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            run = json.loads((root / "run.json").read_bytes())
            run["status"] = "partial"
            for name in ("stdout", "stderr"):
                path = root / run[name].pop("path")
                path.unlink()
                run[name]["stored"] = False
            run["stdout"]["bytes"] = 1025
            (root / "run.json").write_text(json.dumps(run))
            report = review_runs([root])
            self.assertEqual(report["counts"], {"complete": 0, "partial": 1, "invalid": 0})
            self.assertIsNone(report["runs"][0]["analysis"])

    def test_complete_replayed_from_stdout_and_copied_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            roots = [Path(folder) / name for name in ("original", "copy")]
            for root in roots:
                root.mkdir()
                fixture(root)
                (root / "trial.json").write_text("unrelated stale contents")
            report = review_runs(roots)
            self.assertEqual(report["counts"], {"complete": 1, "partial": 0, "invalid": 1})
            self.assertEqual(report["runs"][1]["reason"], "duplicate run metadata")

    def test_false_complete_with_nonzero_exit_is_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            run = json.loads((root / "run.json").read_bytes())
            run["returncode"] = 1
            (root / "run.json").write_text(json.dumps(run))
            self.assertEqual(review_runs([root])["counts"]["invalid"], 1)

    def test_receipt_without_exit_evidence_stays_partial(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            run = json.loads((root / "run.json").read_bytes())
            run["status"] = "running"
            for field in ("process_status", "returncode", "stdout", "stderr"):
                del run[field]
            (root / "run.json").write_text(json.dumps(run))
            report = review_runs([root])
            self.assertEqual(report["counts"], {"complete": 0, "partial": 1, "invalid": 0})
            self.assertIsNone(report["runs"][0]["analysis"])

    def test_duplicate_directory_and_manifest_tamper_are_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            self.assertEqual(review_runs([root, root])["counts"]["invalid"], 1)
            (root / "manifest.json").write_bytes(b"{}")
            self.assertEqual(review_runs([root])["counts"]["invalid"], 1)
