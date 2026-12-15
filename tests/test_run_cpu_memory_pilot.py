import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.run_cpu_memory_pilot import run_cpu_memory_pilot
from tests.test_plan_cpu_memory_pilot import manifest


class TestRunCpuMemoryPilot(unittest.TestCase):
    def test_journal_preserves_open_start_if_clock_does_not_advance(self):
        for finish in (101, 100):
            with self.subTest(finish=finish), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                path = root / "manifest.json"
                path.write_text(json.dumps(manifest()))
                output = root / "dist/synapse/clock"
                with (patch("benchmarks.run_cpu_memory_pilot.ROOT", root),
                      patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"),
                      patch("benchmarks.run_cpu_memory_pilot._project_head", return_value="a" * 40),
                      patch("benchmarks.run_cpu_memory_pilot.time.perf_counter_ns", side_effect=[100, 101, finish]),
                      patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory",
                            side_effect=OSError("synthetic launch failure"))):
                    result = run_cpu_memory_pilot(path, "collector", output)
                self.assertFalse(result["complete"])
                self.assertIn("clock did not advance", result["reason"])
                journal = json.loads((output / "journal.json").read_bytes())
                self.assertEqual(journal["events"], [{"slot": 1, "event": "start", "elapsed_ns": 1}])

    def test_interruption_preserves_open_start(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest()))
            output = root / "dist/synapse/interrupted"
            with (patch("benchmarks.run_cpu_memory_pilot.ROOT", root),
                  patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"),
                  patch("benchmarks.run_cpu_memory_pilot._project_head", return_value="a" * 40),
                  patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory", side_effect=KeyboardInterrupt) as launch):
                with self.assertRaises(KeyboardInterrupt):
                    run_cpu_memory_pilot(path, "collector", output)
            launch.assert_called_once()
            journal = json.loads((output / "journal.json").read_bytes())
            self.assertEqual([(event["slot"], event["event"]) for event in journal["events"]], [(1, "start")])

    def test_sequential_complete_and_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest()))
            calls = []
            def launch(manifest_path, collector, config, invocation, output):
                calls.append((config, invocation))
                run_dir = output / config
                run_dir.mkdir()
                summary = {"run_id": config, "status": "complete", "configuration_id": config,
                           "invocation_id": invocation, "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "project_git_commit": "a" * 40}
                (run_dir / "run.json").write_text(json.dumps(summary))
                return run_dir, summary
            with patch("benchmarks.run_cpu_memory_pilot.ROOT", root), \
                 patch("benchmarks.run_cpu_memory_pilot._project_head", return_value="a" * 40), \
                 patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"), \
                 patch("benchmarks.run_cpu_memory_pilot.time.monotonic_ns", return_value=0), \
                 patch("benchmarks.run_cpu_memory_pilot.time.perf_counter_ns", side_effect=range(9)), \
                 patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory", side_effect=launch):
                result = run_cpu_memory_pilot(path, "collector", root / "dist/synapse/pilot")
                self.assertTrue(result["complete"])
                self.assertEqual(calls, [("c%d" % i, "i%d" % i) for i in range(4)])
                journal = json.loads(Path(result["journal_path"]).read_bytes())
                self.assertEqual(len(journal["events"]), 8)
                self.assertEqual([x["slot"] for x in journal["events"]], [1, 1, 2, 2, 3, 3, 4, 4])
                self.assertEqual([x["elapsed_ns"] for x in journal["events"]], list(range(1, 9)))
                self.assertEqual(len(journal["events"][1]["receipt_sha256"]), 64)
                with self.assertRaises(FileExistsError):
                    run_cpu_memory_pilot(path, "collector", root / "dist/synapse/pilot")
                with self.assertRaises(ValueError):
                    run_cpu_memory_pilot(path, "collector", root / "outside")
            calls.clear()
            def failed(*args):
                calls.append(1)
                raise OSError("synthetic failure")
            with patch("benchmarks.run_cpu_memory_pilot.ROOT", root), \
                 patch("benchmarks.run_cpu_memory_pilot._project_head", return_value="a" * 40), \
                 patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"), \
                 patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory", side_effect=failed):
                result = run_cpu_memory_pilot(path, "collector", root / "dist/synapse/failed")
                self.assertFalse(result["complete"])
                self.assertEqual(len(calls), 1)
                journal = json.loads(Path(result["journal_path"]).read_bytes())
                self.assertEqual(journal["events"][1]["outcome"], "failed")
                self.assertIsNone(journal["events"][1]["receipt_sha256"])

    def test_partial_and_changed_manifest_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest()))
            def partial(*args):
                run_dir = args[-1] / "run"
                run_dir.mkdir()
                summary = {"run_id": "r", "status": "partial", "configuration_id": args[2],
                           "invocation_id": args[3], "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "project_git_commit": "a" * 40}
                (run_dir / "run.json").write_text(json.dumps(summary))
                return run_dir, summary
            with patch("benchmarks.run_cpu_memory_pilot.ROOT", root), \
                 patch("benchmarks.run_cpu_memory_pilot._project_head", return_value="a" * 40), \
                 patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"), \
                 patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory", side_effect=partial):
                result = run_cpu_memory_pilot(path, "collector", root / "dist/synapse/partial")
                self.assertEqual(result["attempted_slots"], 1)
                self.assertFalse(result["complete"])
                journal = json.loads(Path(result["journal_path"]).read_bytes())
                self.assertEqual(journal["events"][1]["outcome"], "returned")
            def mutate(*args):
                result = partial(*args)
                result[1]["status"] = "complete"
                (result[0] / "run.json").write_text(json.dumps(result[1]))
                path.write_text("{}")
                return result
            with patch("benchmarks.run_cpu_memory_pilot.ROOT", root), \
                 patch("benchmarks.run_cpu_memory_pilot._project_head", return_value="a" * 40), \
                 patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"), \
                 patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory", side_effect=mutate):
                result = run_cpu_memory_pilot(path, "collector", root / "dist/synapse/changed")
                self.assertEqual(result["attempted_slots"], 1)
                self.assertIn("manifest changed", result["reason"])

    def test_receipt_mismatch_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest()))
            def mismatch(*args):
                run_dir = args[-1] / "run"
                run_dir.mkdir()
                summary = {"run_id": "r", "status": "complete", "configuration_id": args[2],
                           "invocation_id": args[3], "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "project_git_commit": "a" * 40}
                (run_dir / "run.json").write_text(json.dumps(dict(summary, invocation_id="wrong")))
                return run_dir, summary
            with patch("benchmarks.run_cpu_memory_pilot.ROOT", root), \
                 patch("benchmarks.run_cpu_memory_pilot._project_head", return_value="a" * 40), \
                 patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"), \
                 patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory", side_effect=mismatch) as launcher:
                result = run_cpu_memory_pilot(path, "collector", root / "dist/synapse/mismatch")
                self.assertFalse(result["complete"])
                self.assertEqual(launcher.call_count, 1)
                journal = json.loads(Path(result["journal_path"]).read_bytes())
                self.assertEqual(journal["events"][1]["outcome"], "failed")

    def test_head_change_stops_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest()))
            with patch("benchmarks.run_cpu_memory_pilot.ROOT", root), \
                 patch("benchmarks.run_cpu_memory_pilot._project_head", side_effect=["a" * 40, "b" * 40]), \
                 patch("benchmarks.run_cpu_memory_pilot.verify_manifest_committed"), \
                 patch("benchmarks.run_cpu_memory_pilot.run_cpu_memory") as launcher:
                result = run_cpu_memory_pilot(path, "collector", root / "dist/synapse/changed-head")
                self.assertEqual(result["attempted_slots"], 0)
                self.assertIn("HEAD changed", result["reason"])
                launcher.assert_not_called()
