import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.review_cpu_memory_pilot import review_cpu_memory_pilot
from benchmarks.summarize_cpu_memory_pilot import summarize_cpu_memory_pilot
from benchmarks.run_cpu_memory import collector_argv
from tests.test_plan_cpu_memory_pilot import manifest


class TestReviewCpuMemoryPilot(unittest.TestCase):
    def test_journal_and_capture_accounting(self):
        with tempfile.TemporaryDirectory() as folder:
            path, journal_path = Path(folder) / "manifest.json", Path(folder) / "journal.json"
            path.write_text(json.dumps(manifest()))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            captures = [{"manifest_sha256": digest, "configuration_id": "c%d" % i,
                         "invocation_id": "i%d" % i, "classification": "complete", "run_id": "r%d" % i,
                         "receipt_sha256": "a" * 64, "project_git_commit": "b" * 40}
                        for i in range(4)]
            events = []
            for i in range(4):
                events.extend([{"slot": i + 1, "event": "start", "elapsed_ns": 2 * i},
                               {"slot": i + 1, "event": "finish", "elapsed_ns": 2 * i + 1,
                                "run_id": "r%d" % i, "outcome": "returned", "receipt_sha256": "a" * 64}])
            journal = {"schema": "synapse-cpu-memory-pilot-journal/0.1", "manifest_sha256": digest,
                       "project_git_commit": "b" * 40, "events": events}
            def review(items, log=journal):
                journal_path.write_text(json.dumps(log))
                with patch("benchmarks.review_cpu_memory_pilot.review_runs", return_value={"runs": items}):
                    return review_cpu_memory_pilot(path, ["synthetic"], journal_path)
            report = review(list(reversed(captures)))
            self.assertTrue(report["paired_comparison_eligible"])
            self.assertEqual(report["order_status"], "journal_consistent")
            mixed = [dict(c) for c in captures]
            mixed[0]["project_git_commit"] = "c" * 40
            self.assertFalse(review(mixed)["paired_comparison_eligible"])
            self.assertFalse(review(captures[:-1])["paired_comparison_eligible"])
            self.assertFalse(review(captures + [captures[0]])["paired_comparison_eligible"])
            partial = [dict(c) for c in captures]
            partial[0]["classification"] = "partial"
            self.assertFalse(review(partial)["paired_comparison_eligible"])
            for replacement in (events[:-1], list(reversed(events)), events + [events[-1]]):
                self.assertFalse(review(captures, dict(journal, events=replacement))["paired_comparison_eligible"])
            changed = [dict(e) for e in events]
            changed[1].update(outcome="failed", run_id=None, receipt_sha256=None, reason="synthetic launch failure")
            self.assertFalse(review(captures, dict(journal, events=changed))["paired_comparison_eligible"])
            failed = review([], dict(journal, events=changed[:2]))
            self.assertEqual(failed["order_status"], "journal_incomplete")
            self.assertEqual(failed["slots"][0]["journal_status"], "failed")
            self.assertEqual(failed["slots"][0]["journal_failure_reason"], "synthetic launch failure")
            interrupted = review([], dict(journal, events=events[:1]))
            self.assertEqual(interrupted["order_status"], "journal_incomplete")
            self.assertEqual(interrupted["slots"][0]["journal_status"], "started")
            changed[1].update(outcome="returned", run_id="wrong", receipt_sha256="a" * 64)
            del changed[1]["reason"]
            self.assertFalse(review(captures, dict(journal, events=changed))["paired_comparison_eligible"])
            changed[1]["elapsed_ns"] = True
            with self.assertRaises(ValueError):
                review(captures, dict(journal, events=changed))
            with patch("benchmarks.review_cpu_memory_pilot.review_runs", return_value={"runs": captures}):
                self.assertFalse(review_cpu_memory_pilot(path, ["synthetic"])["paired_comparison_eligible"])

    def test_empty_and_malformed_journal(self):
        with tempfile.TemporaryDirectory() as folder:
            path, journal = Path(folder) / "manifest.json", Path(folder) / "journal.json"
            path.write_text(json.dumps(manifest()))
            self.assertEqual([x["status"] for x in review_cpu_memory_pilot(path, [])["slots"]], ["missing"] * 4)
            journal.write_text('{"schema":"a","schema":"b"}')
            with self.assertRaises(ValueError):
                review_cpu_memory_pilot(path, [], journal)

    def test_real_synthetic_receipts_bind_journal_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, journal_path = root / "manifest.json", root / "journal.json"
            data = manifest()
            raw_manifest = json.dumps(data).encode()
            path.write_bytes(raw_manifest)
            digest = hashlib.sha256(raw_manifest).hexdigest()
            directories, events = [], []
            for i, entry in enumerate(data["configurations"]):
                run_dir = root / str(i)
                run_dir.mkdir()
                directories.append(run_dir)
                (run_dir / "manifest.json").write_bytes(raw_manifest)
                n = entry["read_bytes"] // 8
                pattern = 0x9E3779B97F4A7C15
                checksum = str(sum(j ^ pattern for j in range(n)) % (1 << 64))
                stdout = json.dumps({"schema": "synapse-memory-cpu-raw/draft", "elements": n,
                    "process_status": "complete", "declared_read_bytes_per_sample": entry["read_bytes"],
                    "requested_samples": 2, "expected_checksum": checksum,
                    "samples": [{"index": j, "elapsed_seconds": 1, "checksum": checksum, "checksum_matches": True} for j in (1, 2)],
                    "position_checks": [{"index": j, "value": str(j ^ pattern)} for j in sorted({0, (n - 1) // 2, n - 1})],
                    "affinity": dict(entry["affinity"], verified_before=True, verified_after=True)}).encode()
                streams = {}
                for name, contents in (("stdout", stdout), ("stderr", b"")):
                    (run_dir / (name + ".txt")).write_bytes(contents)
                    streams[name] = {"stored": True, "path": name + ".txt", "bytes": len(contents),
                                     "sha256": hashlib.sha256(contents).hexdigest()}
                run = {"schema": "synapse-cpu-memory-run/0.1", "manifest_sha256": digest,
                       "collector_sha256": data["reference"]["collector_sha256"], "configuration_id": entry["configuration_id"],
                       "invocation_id": entry["invocation_id"], "run_id": "r%d" % i,
                       "project_git_commit": "b" * 40,
                       "argv": collector_argv("collector", entry, data["budget"]), "status": "complete",
                       "process_status": "complete", "returncode": 0, **streams}
                receipt = json.dumps(run).encode()
                (run_dir / "run.json").write_bytes(receipt)
                events.extend([{"slot": i + 1, "event": "start", "elapsed_ns": 2 * i},
                               {"slot": i + 1, "event": "finish", "elapsed_ns": 2 * i + 1,
                                "outcome": "returned", "run_id": run["run_id"],
                                "receipt_sha256": hashlib.sha256(receipt).hexdigest()}])
            journal_path.write_text(json.dumps({"schema": "synapse-cpu-memory-pilot-journal/0.1",
                                                 "manifest_sha256": digest, "project_git_commit": "b" * 40, "events": events}))
            report = review_cpu_memory_pilot(path, list(reversed(directories)), journal_path)
            self.assertTrue(report["paired_comparison_eligible"])
            self.assertEqual([group["slots"] for group in report["identical_stdout"]], [[1, 4], [2, 3]])
            summary = summarize_cpu_memory_pilot(report)
            self.assertEqual([pair["small_over_large"] for pair in summary["comparisons"]], [0.25, 0.25])
            self.assertEqual(summary["journal_sha256"], hashlib.sha256(journal_path.read_bytes()).hexdigest())
            receipt_path = directories[0] / "run.json"
            receipt_path.write_text(json.dumps(json.loads(receipt_path.read_bytes()), indent=2))
            self.assertFalse(review_cpu_memory_pilot(path, directories, journal_path)["paired_comparison_eligible"])
