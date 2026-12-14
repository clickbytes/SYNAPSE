"""Synthetic artifact verification without launching hardware commands."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_benchmark_runner import valid_manifest
from tests.test_llama_bench_analysis import sample_row
from benchmarks.verify_captured_run import verify_run


def write_fixture(root):
    manifest = valid_manifest()
    manifest["protocol"]["warmup"] = 0
    manifest["protocol"]["repetitions"] = 3
    manifest["commands"] = [c for c in manifest["commands"] if c["phase"] == "measurement"]
    for command in manifest["commands"]:
        argv = command["argv"]
        argv.remove("--no-warmup")
        for flag, value in {"-p": "1", "-n": "0", "-r": "3"}.items():
            argv[argv.index(flag) + 1] = value
    raw = json.dumps(manifest).encode()
    (root / "manifest.json").write_bytes(raw)
    summary = {
        "schema": "synapse-benchmark-run/0.2", "status": "complete",
        "evidence_class": None,
        "iteration_id": manifest["iteration_id"], "question_id": manifest["question_id"],
        "model_sha256": manifest["workload"]["model_sha256"],
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "model_path_local": str(root / "fixture.gguf"), "commands": [],
    }
    inventory = {"llama_bench_executable_sha256": manifest["reference"]["llama_bench_sha256"]}
    (root / "host-inventory.json").write_text(json.dumps(inventory))
    for index, command in enumerate(manifest["commands"]):
        row = sample_row()
        for key, flag in {"n_prompt": "-p", "n_gen": "-n", "n_depth": "-d",
                          "n_threads": "-t", "n_batch": "-b", "n_ubatch": "-ub",
                          "n_gpu_layers": "-ngl"}.items():
            row[key] = int(command["argv"][command["argv"].index(flag) + 1])
        row["build_commit"] = manifest["reference"]["llama_cpp_revision"]
        record = {key: command[key] for key in ("id", "cell", "backend", "phase")}
        record.update(status="complete", process_status="complete", returncode=0,
                      llama_bench_repetitions=3,
                      argv=["/synthetic/bench"] + [
                          a.replace("{model}", summary["model_path_local"]) for a in command["argv"]])
        for stream, data in {"stdout": json.dumps([row]).encode(), "stderr": b""}.items():
            path = "%d.%s.txt" % (index, stream)
            (root / path).write_bytes(data)
            record[stream] = {"stored": True, "path": path, "bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest()}
        summary["commands"].append(record)
    summary["raw_output_bytes_stored"] = sum(
        record[stream]["bytes"] for record in summary["commands"] for stream in ("stdout", "stderr"))
    (root / "run.json").write_text(json.dumps(summary))
    return summary


class TestCapturedRun(unittest.TestCase):
    def test_registered_package_report_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary = write_fixture(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            expected = {"path": "ggml.dll", "sha256": "a" * 64}
            manifest["reference"]["packaged_build_files"] = [expected]
            raw = json.dumps(manifest).encode()
            manifest_path.write_bytes(raw)
            summary["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
            (root / "run.json").write_text(json.dumps(summary))
            self.assertFalse(verify_run(root)["checks_passed"])
            inventory_path = root / "host-inventory.json"
            inventory = json.loads(inventory_path.read_bytes())
            row = {"path": expected["path"], "expected_sha256": expected["sha256"],
                   "observed_sha256": expected["sha256"], "status": "pass"}
            inventory["packaged_build_files"] = {
                "schema": "synapse-build-file-verification/draft", "status": "pass", "files": [row]}
            inventory_path.write_text(json.dumps(inventory))
            self.assertTrue(verify_run(root)["checks_passed"])
            row["observed_sha256"] = "b" * 64
            inventory_path.write_text(json.dumps(inventory))
            self.assertEqual(verify_run(root)["status"], "failed")

    def test_upstream_model_path_is_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary = write_fixture(root)
            for record in summary["commands"]:
                path = root / record["stdout"]["path"]
                rows = json.loads(path.read_text())
                rows[0]["model_filename"] = summary["model_path_local"]
                data = json.dumps(rows).encode()
                path.write_bytes(data)
                record["stdout"].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            summary["raw_output_bytes_stored"] = sum(
                record[stream]["bytes"] for record in summary["commands"] for stream in ("stdout", "stderr"))
            (root / "run.json").write_text(json.dumps(summary))
            self.assertTrue(verify_run(root)["checks_passed"])

    def test_cache_type_mismatch_and_missing_metadata(self):
        for mutation in ("mismatch", "missing"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                summary = write_fixture(root)
                record = summary["commands"][0]
                path = root / record["stdout"]["path"]
                rows = json.loads(path.read_text())
                if mutation == "mismatch":
                    rows[0]["type_k"] = "q8_0"
                else:
                    del rows[0]["type_v"]
                data = json.dumps(rows).encode()
                path.write_bytes(data)
                record["stdout"].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                summary["raw_output_bytes_stored"] = sum(
                    item[stream]["bytes"] for item in summary["commands"] for stream in ("stdout", "stderr"))
                (root / "run.json").write_text(json.dumps(summary))
                report = verify_run(root)
                self.assertEqual(report["status"], "failed" if mutation == "mismatch" else "unverified", report)
                self.assertFalse(report["checks_passed"], report)

    def test_oversized_manifest_budget_returns_failed_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root)
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["budget"]["max_minutes"] = 10 ** 400
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(verify_run(root)["status"], "failed")

    def test_cli_reports_consistency_and_tampering_without_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary = write_fixture(root)
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            command = [sys.executable, "-m", "benchmarks.verify_captured_run", str(root)]
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, text=True, timeout=30, check=False)
            report = json.loads(result.stdout, parse_constant=lambda value: self.fail(value))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(report["status"], "unverified")
            self.assertTrue(report["checks_passed"])
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

            (root / summary["commands"][0]["stdout"]["path"]).write_bytes(b"tampered")
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, text=True, timeout=30, check=False)
            report = json.loads(result.stdout, parse_constant=lambda value: self.fail(value))
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_artifact_file_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary = write_fixture(root)
            summary["commands"][1]["stderr"] = dict(summary["commands"][0]["stderr"])
            (root / "run.json").write_text(json.dumps(summary))
            self.assertEqual(verify_run(root)["status"], "failed")

    def test_malformed_summary_sections_return_reports(self):
        for filename in ("run.json", "host-inventory.json"):
            for value in ([], "invalid", None):
                with self.subTest(filename=filename, value=value), tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    write_fixture(root)
                    (root / filename).write_text(json.dumps(value))
                    self.assertEqual(verify_run(root)["status"], "failed")

    def test_nonstring_model_path_is_unverified(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary = write_fixture(root)
            summary["model_path_local"] = 42
            (root / "run.json").write_text(json.dumps(summary))
            report = verify_run(root)
            self.assertEqual(report["status"], "unverified")
            self.assertFalse(report["checks_passed"])

    def test_build_prefix_never_certifies_scientific_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            summary = write_fixture(root)
            for record in summary["commands"]:
                path = root / record["stdout"]["path"]
                rows = json.loads(path.read_text())
                rows[0]["build_commit"] = rows[0]["build_commit"][:7]
                data = json.dumps(rows).encode()
                path.write_bytes(data)
                record["stdout"].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            summary["raw_output_bytes_stored"] = sum(
                record[stream]["bytes"] for record in summary["commands"] for stream in ("stdout", "stderr"))
            (root / "run.json").write_text(json.dumps(summary))
            report = verify_run(root)
            self.assertEqual(report["status"], "unverified", report)
            self.assertIsNone(report["evidence_class"])

    def test_consistent_artifacts_remain_scientifically_unverified(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root)
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            report = verify_run(root)
            self.assertNotEqual(report["status"], "failed", report)
            self.assertTrue(report["checks_passed"], report)
            self.assertIsNone(report["evidence_class"])
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_tampering_and_incomplete_runs_fail(self):
        for change in ("stream", "manifest", "missing", "partial", "escape", "metadata", "build", "repetitions",
                       "command_order", "argv", "model_hash", "executable_hash", "duplicate_rows", "empty_json",
                       "invalid_json", "bool_metadata", "oversized_number"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                summary = write_fixture(root)
                record = summary["commands"][0]
                path = root / record["stdout"]["path"]
                if change == "stream":
                    path.write_bytes(b"tampered")
                elif change == "manifest":
                    (root / "manifest.json").write_bytes(b"{}")
                elif change == "missing":
                    path.unlink()
                elif change == "partial":
                    summary["status"] = "partial"
                elif change == "escape":
                    record["stdout"]["path"] = "../outside.json"
                elif change == "command_order":
                    summary["commands"].reverse()
                elif change == "argv":
                    record["argv"][record["argv"].index("-t") + 1] = "2"
                elif change == "model_hash":
                    summary["model_sha256"] = "f" * 64
                elif change == "executable_hash":
                    (root / "host-inventory.json").write_text(json.dumps({
                        "llama_bench_executable_sha256": "f" * 64}))
                else:
                    rows = json.loads(path.read_text())
                    if change == "oversized_number":
                        rows[0]["samples_ns"][0] = 10 ** 400
                    elif change == "bool_metadata":
                        rows[0]["n_prompt"] = True
                    elif change == "metadata":
                        rows[0]["n_threads"] = 1
                    elif change == "build":
                        rows[0]["build_commit"] = "f" * 40
                    elif change == "repetitions":
                        rows[0]["samples_ts"].pop()
                        rows[0]["samples_ns"].pop()
                    elif change == "duplicate_rows":
                        rows.append(dict(rows[0]))
                    else:
                        rows = []
                    data = b"invalid JSON" if change == "invalid_json" else json.dumps(rows).encode()
                    path.write_bytes(data)
                    record["stdout"].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                (root / "run.json").write_text(json.dumps(summary))
                self.assertEqual(verify_run(root)["status"], "failed")
