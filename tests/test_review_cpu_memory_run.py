import hashlib
import json
import shutil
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
    def test_modern_run_id_and_arguments(self):
        with tempfile.TemporaryDirectory() as folder:
            first, copy = (Path(folder) / name for name in ("first", "copy"))
            first.mkdir()
            fixture(first)
            manifest = json.loads((first / "manifest.json").read_bytes())
            manifest.update(iteration_id="I-0001", question_id="Q-0001")
            manifest["budget"].update(max_allocation_bytes=24, max_read_bytes=24, max_seconds=1)
            manifest["configurations"][0]["affinity"] = {"platform": "linux", "cpu": 2}
            raw = json.dumps(manifest).encode()
            (first / "manifest.json").write_bytes(raw)
            run = json.loads((first / "run.json").read_bytes())
            stdout = json.loads((first / "stdout.txt").read_bytes())
            stdout["affinity"] = {"platform": "linux", "cpu": 2, "verified_before": True, "verified_after": True}
            stdout_raw = json.dumps(stdout).encode()
            (first / "stdout.txt").write_bytes(stdout_raw)
            run["stdout"].update(bytes=len(stdout_raw), sha256=hashlib.sha256(stdout_raw).hexdigest())
            run.update(manifest_sha256=hashlib.sha256(raw).hexdigest(), run_id="attempt-1",
                       argv=["collector", "--elements", "3", "--samples", "1", "--max-bytes", "24",
                             "--max-read-bytes", "24", "--affinity-cpu", "2"])
            (first / "run.json").write_text(json.dumps(run, indent=2))
            shutil.copytree(first, copy)
            (copy / "run.json").write_text(json.dumps(run, separators=(",", ":")))
            report = review_runs([first, copy])
            self.assertEqual(report["runs"][1]["reason"], "duplicate run ID")
            run["run_id"] = "attempt-2"
            (copy / "run.json").write_text(json.dumps(run))
            report = review_runs([first, copy])
            self.assertEqual(report["counts"]["complete"], 2)
            self.assertEqual(report["repeated_invocations"][0]["capture_count"], 2)
            self.assertEqual(report["repeated_invocations"][0]["distinct_declared_run_ids"], 2)
            for index in (2, 6, 10):
                changed = dict(run, argv=run["argv"].copy())
                changed["argv"][index] = "9999"
                (copy / "run.json").write_text(json.dumps(changed))
                self.assertEqual(review_runs([copy])["counts"]["invalid"], 1)
            manifest["configurations"].append(dict(manifest["configurations"][0], configuration_id="sibling",
                                                   invocation_id="two", read_bytes=32))
            raw = json.dumps(manifest).encode()
            (copy / "manifest.json").write_bytes(raw)
            run["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
            (copy / "run.json").write_text(json.dumps(run))
            self.assertIn("collector work limits", review_runs([copy])["runs"][0]["reason"])

    def test_legacy_identity_limit_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            report = review_runs([root])
            self.assertIn("legacy receipt", report["runs"][0]["identity_verification"])
            self.assertEqual(report["counts"]["complete"], 1)

    def test_legacy_arguments_without_run_id_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            manifest = json.loads((root / "manifest.json").read_bytes())
            manifest["budget"].update(max_allocation_bytes=24, max_read_bytes=24)
            raw = json.dumps(manifest).encode()
            (root / "manifest.json").write_bytes(raw)
            run = json.loads((root / "run.json").read_bytes())
            run.update(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                       argv=["collector", "--elements", "3", "--samples", "1", "--max-bytes", "24", "--max-read-bytes", "24"])
            (root / "run.json").write_text(json.dumps(run))
            report = review_runs([root])
            self.assertEqual(report["counts"]["complete"], 1)
            self.assertIn("run ID unavailable", report["runs"][0]["identity_verification"])
            run["argv"][2] = "9999"
            (root / "run.json").write_text(json.dumps(run))
            self.assertEqual(review_runs([root])["counts"]["invalid"], 1)
            del run["argv"]
            run["run_id"] = "attempt"
            (root / "run.json").write_text(json.dumps(run))
            self.assertEqual(review_runs([root])["counts"]["invalid"], 1)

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
            self.assertEqual(report["repeated_invocations"][0]["capture_count"], 2)
            self.assertEqual(report["repeated_invocations"][0]["distinct_declared_run_ids"], 0)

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
