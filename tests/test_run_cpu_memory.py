import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import patch

from benchmarks import run_cpu_memory as launcher
from benchmarks.plan_cpu_memory_pilot import plan_cpu_memory_pilot
from benchmarks.review_cpu_memory_run import review_runs


def fixture(root):
    executable = root / "collector.exe"
    executable.write_bytes(b"synthetic executable")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "synapse-memory-manifest/0.1",
        "status": "preregistered", "iteration_id": "I-0001", "question_id": "Q-0001",
        "reference": {"collector_sha256": hashlib.sha256(executable.read_bytes()).hexdigest()},
        "budget": {"max_allocation_bytes": 64, "max_read_bytes": 128,
                   "max_seconds": 1, "max_output_bytes": 2048},
        "configurations": [{
            "configuration_id": "small", "invocation_id": "one",
            "operation": "streaming", "boundary": "one timed read",
            "expected_samples": 2, "read_bytes": 24, "write_bytes": 0,
            "provenance": {"kernel": "synthetic", "device": "synthetic CPU",
                           "footprint": "24 bytes", "placement": "unverified"},
        }],
    }), encoding="utf-8")
    return manifest, executable


class TestRunCpuMemory(unittest.TestCase):
    def test_chase_mocked_capture_and_offline_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            document = json.loads(manifest.read_bytes())
            document["budget"] = {"max_payload_bytes": 128, "max_total_hops": 10,
                                  "max_seconds": 1, "max_output_bytes": 2048}
            entry = document["configurations"][0]
            entry.update(operation="dependent-hop", nodes=4, hops=5, seed="42", start="0",
                         cycle_algorithm="splitmix64-fisher-yates/1", max_payload_bytes=128, max_total_hops=10)
            entry.pop("read_bytes")
            entry.pop("write_bytes")
            manifest.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "requires streaming"):
                plan_cpu_memory_pilot(manifest)
            raw = json.dumps({"schema": "synapse-memory-cpu-chase-raw/0.1", "process_status": "complete",
                "scientific_acceptance": "unverified", "nodes": 4, "hops": 5, "requested_samples": 2,
                "max_payload_bytes": 128, "max_total_hops": 10, "seed": "42", "start": "0",
                "cycle_algorithm": "splitmix64-fisher-yates/1", "oracle_coverage": "validated-single-cycle-order",
                "expected_terminal": "3", "samples": [{"index": i, "terminal": "3", "terminal_matches": True,
                                                           "elapsed_seconds": 1e-6} for i in (1, 2)]}).encode()
            responses = [CompletedProcess([], 0, "synthetic-head\n"), CompletedProcess([], 0, ""),
                         CompletedProcess([], 0, raw, b"")]
            with (patch.object(launcher, "ROOT", root), patch.object(launcher, "verify_manifest_committed"),
                  patch.object(launcher.subprocess, "run", side_effect=responses) as process):
                directory, summary = launcher.run_cpu_memory(manifest, executable, "small", "one", root / "dist/synapse")
            self.assertEqual(process.call_args.args[0], [str(executable.resolve(strict=True)), "--nodes", "4", "--hops", "5", "--samples", "2",
                "--seed", "42", "--start", "0", "--max-payload-bytes", "128", "--max-total-hops", "10"])
            self.assertEqual(summary["status"], "complete")
            report = review_runs([directory])
            self.assertEqual(report["counts"]["complete"], 1)
            analysis = report["runs"][0]["analysis"]
            self.assertEqual(analysis["summary"]["units"], "ns/hop")
            self.assertAlmostEqual(analysis["summary"]["median"], 200)
            run = json.loads((directory / "run.json").read_bytes())
            run["argv"][2] = "5"
            (directory / "run.json").write_text(json.dumps(run))
            self.assertEqual(review_runs([directory])["counts"]["invalid"], 1)

    def test_chase_invalid_manifests_do_not_spawn(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            base = json.loads(manifest.read_bytes())
            base["budget"] = {"max_payload_bytes": 128, "max_total_hops": 10, "max_seconds": 1, "max_output_bytes": 2048}
            entry = base["configurations"][0]
            entry.update(operation="dependent-hop", nodes=4, hops=5, seed="42", start="0",
                         cycle_algorithm="splitmix64-fisher-yates/1", max_payload_bytes=128, max_total_hops=10)
            entry.pop("read_bytes")
            entry.pop("write_bytes")
            for change, error in (
                (lambda d: d["configurations"][0].update(seed="042"), "canonical uint64"),
                (lambda d: d["configurations"][0].update(max_total_hops=11), "work caps differ"),
                (lambda d: d["configurations"].append(dict(d["configurations"][0], operation="streaming")), "homogeneous operation"),
            ):
                document = json.loads(json.dumps(base))
                change(document)
                manifest.write_text(json.dumps(document))
                with patch.object(launcher.subprocess, "run") as process:
                    with self.assertRaisesRegex(ValueError, error):
                        launcher.run_cpu_memory(manifest, executable, "small", "one", root / "dist/synapse")
                    process.assert_not_called()

    def test_bad_position_policy_never_starts_collector(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            document = json.loads(manifest.read_bytes())
            document["configurations"][0]["position_checks"] = "true"
            manifest.write_text(json.dumps(document))
            with patch.object(launcher.subprocess, "run") as process:
                with self.assertRaisesRegex(ValueError, "position_checks declaration must be boolean"):
                    launcher.run_cpu_memory(manifest, executable, "small", "one", root / "dist" / "synapse")
            process.assert_not_called()
            self.assertFalse((root / "dist").exists())

    def test_manifest_mismatch_aborts_before_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            with (patch.object(launcher, "ROOT", root),
                  patch.object(launcher, "verify_manifest_committed", side_effect=ValueError("manifest mismatch")),
                  patch.object(launcher.subprocess, "run") as process):
                with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                    launcher.run_cpu_memory(manifest, executable, "small", "one", root / "dist" / "synapse")
            process.assert_not_called()
            self.assertFalse((root / "dist").exists())

    def test_bad_executable_hash_never_starts_collector(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            executable.write_bytes(b"changed")
            output = root / "dist" / "synapse"
            with (patch.object(launcher, "ROOT", root),
                  patch.object(launcher, "verify_manifest_committed"),
                  patch.object(launcher.subprocess, "run") as process):
                with self.assertRaises(ValueError):
                    launcher.run_cpu_memory(manifest, executable, "small", "one", output)
            process.assert_not_called()
            self.assertFalse(output.exists())

    def test_timeout_preserves_valid_capture_as_partial(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            checksum = str(sum(i ^ 0x9E3779B97F4A7C15 for i in range(3)) % (1 << 64))
            raw = json.dumps({
                "schema": "synapse-memory-cpu-raw/draft", "elements": 3,
                "process_status": "complete", "declared_read_bytes_per_sample": 24,
                "requested_samples": 2, "expected_checksum": checksum,
                "samples": [{"index": i, "elapsed_seconds": 1,
                             "checksum": checksum, "checksum_matches": True} for i in (1, 2)],
            }).encode()
            argv = [str(executable.resolve(strict=True)), "--elements", "3", "--samples", "2",
                    "--max-bytes", "64", "--max-read-bytes", "128"]
            responses = [CompletedProcess([], 0, "synthetic-head\n"), CompletedProcess([], 0, ""),
                         TimeoutExpired(argv, 1, output=raw, stderr=b"prefix")]
            with (patch.object(launcher, "ROOT", root),
                  patch.object(launcher, "verify_manifest_committed"),
                  patch.object(launcher.subprocess, "run", side_effect=responses) as process):
                directory, summary = launcher.run_cpu_memory(manifest, executable, "small", "one",
                                                              root / "dist" / "synapse")
            self.assertEqual(process.call_args.args[0], argv)
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(summary["process_status"], "timed_out")
            self.assertIsNone(summary["returncode"])
            self.assertEqual((directory / "stdout.txt").read_bytes(), raw)
            self.assertEqual((directory / "stderr.txt").read_bytes(), b"prefix")
            trial = json.loads((directory / "trial.json").read_bytes())
            self.assertEqual(trial["process_status"], "partial")

    def test_selected_affinity_is_mapped_to_platform_specific_arguments(self):
        cases = [("win32", {"platform": "windows", "cpu": 0, "group": 0}, ["--affinity-cpu", "0", "--affinity-group", "0"]),
                 ("linux", {"platform": "linux", "cpu": 1}, ["--affinity-cpu", "1"])]
        for platform, affinity, suffix in cases:
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                manifest, executable = fixture(root)
                document = json.loads(manifest.read_bytes())
                document["configurations"][0]["affinity"] = affinity
                manifest.write_text(json.dumps(document), encoding="utf-8")
                responses = [CompletedProcess([], 0, "synthetic-head\n"), CompletedProcess([], 0, ""),
                             CompletedProcess([], 1, b"", b"synthetic failure")]
                with (patch.object(launcher, "ROOT", root), patch.object(launcher.sys, "platform", platform),
                      patch.object(launcher, "verify_manifest_committed"),
                      patch.object(launcher.subprocess, "run", side_effect=responses) as process):
                    launcher.run_cpu_memory(manifest, executable, "small", "one", root / "dist" / "synapse")
                self.assertEqual(process.call_args.args[0][-len(suffix):], suffix)

    def test_registered_topology_is_retained_and_checked_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            document = json.loads(manifest.read_bytes())
            snapshot = (Path(__file__).resolve().parents[1] / "experiments" / "inventory" /
                        "host-windows-topology-2026-12-15.json").read_bytes()
            (root / "topology.json").write_bytes(snapshot)
            document["reference"]["windows_topology"] = {
                "path": "topology.json", "sha256": hashlib.sha256(snapshot).hexdigest()}
            affinity = {"platform": "windows", "cpu": 0, "group": 0}
            document["configurations"][0]["affinity"] = affinity
            manifest.write_text(json.dumps(document), encoding="utf-8")
            responses = [CompletedProcess([], 0, "synthetic-head\n"), CompletedProcess([], 0, ""),
                         CompletedProcess([], 1, b"", b"synthetic failure")]
            with (patch.object(launcher, "ROOT", root), patch.object(launcher.sys, "platform", "win32"),
                  patch.object(launcher, "verify_manifest_committed"),
                  patch.object(launcher.subprocess, "run", side_effect=responses) as process):
                directory, summary = launcher.run_cpu_memory(manifest, executable, "small", "one",
                                                              root / "dist" / "synapse")
                self.assertEqual((directory / "windows-topology.json").read_bytes(), snapshot)
                self.assertEqual(summary["windows_topology"]["target"]["cpu"], affinity["cpu"])
                self.assertEqual(review_runs([directory])["counts"]["partial"], 1)
                (directory / "windows-topology.json").write_bytes(snapshot + b" ")
                self.assertEqual(review_runs([directory])["counts"]["invalid"], 1)
                (root / "topology.json").write_bytes(snapshot + b" ")
                process.reset_mock()
                with self.assertRaisesRegex(ValueError, "snapshot hash mismatch"):
                    launcher.run_cpu_memory(manifest, executable, "small", "one", root / "dist" / "synapse")
                process.assert_not_called()

    def test_real_child_timeout_retains_flushed_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, executable = fixture(root)
            original_run = subprocess.run

            def invoke(argv, **kwargs):
                if argv[0] == "git":
                    return CompletedProcess(argv, 0, "synthetic-head\n" if argv[1] == "rev-parse" else "")
                return original_run([sys.executable, "-c",
                                     "import time; print('synthetic prefix', flush=True); time.sleep(60)"], **kwargs)

            with (patch.object(launcher, "ROOT", root),
                  patch.object(launcher, "verify_manifest_committed"),
                  patch.object(launcher.subprocess, "run", side_effect=invoke)):
                directory, summary = launcher.run_cpu_memory(manifest, executable, "small", "one",
                                                              root / "dist" / "synapse")
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(summary["process_status"], "timed_out")
            self.assertEqual((directory / "stdout.txt").read_bytes().splitlines(), [b"synthetic prefix"])
