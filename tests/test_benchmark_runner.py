"""Manifest checks only; these tests do not launch a benchmark."""

import json
import hashlib
import math
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benchmarks.run_frozen_matrix as runner
from benchmarks.run_frozen_matrix import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


def valid_manifest():
    commands = []
    for backend in ("cpu", "cuda"):
        offload = "0" if backend == "cpu" else "999"
        commands.extend([
            {
                "id": "%s-warmup" % backend,
                "cell": "p128-n64",
                "backend": backend,
                "phase": "warmup",
                "argv": ["-m", "{model}", "-p", "128", "-n", "64", "-d", "0", "-b", "1", "-ub", "1", "-t", "16", "-ctk", "f16", "-ctv", "f16", "-ngl", offload, "--no-warmup", "-r", "1", "-o", "json"],
            },
            {
                "id": "%s-measurement" % backend,
                "cell": "p128-n64",
                "backend": backend,
                "phase": "measurement",
                "argv": ["-m", "{model}", "-p", "128", "-n", "64", "-d", "0", "-b", "1", "-ub", "1", "-t", "16", "-ctk", "f16", "-ctv", "f16", "-ngl", offload, "--no-warmup", "-r", "10", "-o", "json"],
            },
        ])
    return {
        "schema": "synapse-experiment/0.2",
        "status": "preregistered",
        "iteration_id": "I-0001",
        "question_id": "Q-0001",
        "workload": {"model_sha256": "a" * 64},
        "reference": {
            "llama_cpp_revision": "0123456789abcdef0123456789abcdef01234567",
            "llama_bench_sha256": "b" * 64,
        },
        "protocol": {
            "warmup": 1,
            "repetitions": 10,
            "quality_gate": "same model and quantization",
            "measurement_boundary": "llama-bench process wall time",
            "stop_criteria": "stop at the frozen run budget",
        },
        "budget": {"max_minutes": 30, "max_output_bytes": 1024 * 1024},
        "commands": commands,
    }


class TestRunnerReceiptWrite(unittest.TestCase):
    def test_atomic_replacement_keeps_legacy_json_bytes(self):
        value = {"status": "complete", "detail": "é", "commands": []}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            runner.write_json(path, {"status": "running"})
            runner.write_json(path, value)
            expected = Path(folder) / "expected.json"
            expected.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            self.assertEqual(path.read_bytes(), expected.read_bytes())
            self.assertEqual(sorted(entry.name for entry in path.parent.iterdir()), ["expected.json", "run.json"])

    def test_failed_flush_or_replace_preserves_previous_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            runner.write_json(path, {"status": "running"})
            previous = path.read_bytes()
            for operation in ("fsync", "replace"):
                with self.subTest(operation=operation), patch.object(runner.os, operation, side_effect=OSError(operation)):
                    with self.assertRaisesRegex(OSError, operation):
                        runner.write_json(path, {"status": "complete"})
                self.assertEqual(path.read_bytes(), previous)
                self.assertEqual(list(path.parent.iterdir()), [path])
            with self.assertRaises(ValueError):
                runner.write_json(path, {"seconds": float("nan")})
            self.assertEqual(path.read_bytes(), previous)


class TestBenchmarkRunnerManifest(unittest.TestCase):
    def test_complete_preregistration_is_accepted(self):
        manifest = valid_manifest()
        self.assertIs(validate_manifest(manifest), manifest)

    def test_iteration_and_question_ids_cannot_be_swapped(self):
        manifest = valid_manifest()
        manifest["iteration_id"] = "Q-0001"
        manifest["question_id"] = "I-0001"
        with self.assertRaises(ValueError):
            validate_manifest(manifest)

        for field, invalid in (("iteration_id", "Q-0001"), ("question_id", "I-0001")):
            with self.subTest(field=field):
                manifest = valid_manifest()
                manifest[field] = invalid
                with self.assertRaises(ValueError):
                    validate_manifest(manifest)

    def test_revision_requires_full_lowercase_git_hash(self):
        for revision in ("master", "0123456789abcdef", "g" * 40, "", "A" * 40):
            with self.subTest(revision=revision):
                manifest = valid_manifest()
                manifest["reference"]["llama_cpp_revision"] = revision
                with self.assertRaises(ValueError):
                    validate_manifest(manifest)

    def test_nested_sections_must_be_objects(self):
        for section in ("workload", "reference", "protocol", "budget"):
            for value in (None, [], "invalid"):
                with self.subTest(section=section, value=value):
                    manifest = valid_manifest()
                    manifest[section] = value
                    with self.assertRaises(ValueError):
                        validate_manifest(manifest)

    def test_external_warmup_must_precede_measurement(self):
        manifest = valid_manifest()
        manifest["commands"][0], manifest["commands"][1] = (
            manifest["commands"][1], manifest["commands"][0]
        )
        with self.assertRaises(ValueError):
            validate_manifest(manifest)

    def test_example_fixture_is_rejected(self):
        path = ROOT / "experiments" / "configurations" / "llama-baseline.example.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "preregistered"):
            validate_manifest(manifest)

    def test_both_backends_and_model_placeholder_are_required(self):
        manifest = valid_manifest()
        manifest["commands"] = [item for item in manifest["commands"] if item["backend"] == "cpu"]
        with self.assertRaisesRegex(ValueError, "both cpu and cuda"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        manifest["commands"][0]["argv"] = ["-m", "model.gguf"]
        with self.assertRaisesRegex(ValueError, "placeholder"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        measurement_argv = manifest["commands"][1]["argv"]
        measurement_argv[measurement_argv.index("-r") + 1] = "9"
        with self.assertRaisesRegex(ValueError, "declared warmup or measurement count"):
            validate_manifest(manifest)

    def test_backend_labels_must_match_requested_gpu_layer_offload(self):
        manifest = valid_manifest()
        cpu_argv = manifest["commands"][0]["argv"]
        cpu_argv[cpu_argv.index("-ngl") + 1] = "999"
        with self.assertRaisesRegex(ValueError, "cpu command.*-ngl 0"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        cuda_argv = manifest["commands"][2]["argv"]
        cuda_argv[cuda_argv.index("-ngl") + 1] = "0"
        with self.assertRaisesRegex(ValueError, "cuda command.*-ngl"):
            validate_manifest(manifest)

    def test_cpu_and_cuda_cells_must_match_except_offload_and_repetitions(self):
        manifest = valid_manifest()
        for item in manifest["commands"][2:4]:
            item["argv"][item["argv"].index("-p") + 1] = "512"
        with self.assertRaisesRegex(ValueError, "match except for -ngl and -r"):
            validate_manifest(manifest)

    def test_multi_value_sweeps_must_be_split_into_cells(self):
        manifest = valid_manifest()
        argv = manifest["commands"][0]["argv"]
        argv[argv.index("-t") + 1] = "10,16"
        with self.assertRaisesRegex(ValueError, "split comma sweeps into cells"):
            validate_manifest(manifest)

    def test_explicit_positive_output_budget_is_required(self):
        manifest = valid_manifest()
        manifest["budget"]["max_output_bytes"] = 0
        with self.assertRaisesRegex(ValueError, "max_output_bytes"):
            validate_manifest(manifest)

    def test_nonfinite_or_boolean_budgets_and_counts_are_rejected(self):
        manifest = valid_manifest()
        manifest["budget"]["max_minutes"] = math.nan
        with self.assertRaisesRegex(ValueError, "max_minutes"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        manifest["budget"]["max_minutes"] = True
        with self.assertRaisesRegex(ValueError, "max_minutes"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        manifest["protocol"]["warmup"] = True
        with self.assertRaisesRegex(ValueError, "protocol.warmup"):
            validate_manifest(manifest)

    def test_builtin_warmup_allows_zero_external_warmup_commands(self):
        manifest = valid_manifest()
        manifest["protocol"]["warmup"] = 0
        manifest["commands"] = [
            command for command in manifest["commands"] if command["phase"] != "warmup"
        ]
        for command in manifest["commands"]:
            command["argv"].remove("--no-warmup")
        self.assertIs(validate_manifest(manifest), manifest)

        manifest["commands"][0]["argv"].append("--no-warmup")
        with self.assertRaisesRegex(ValueError, "built-in warm-up"):
            validate_manifest(manifest)

    def test_output_budget_stops_commands_without_storing_over_cap_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            root.mkdir()
            model_path = root / "model.gguf"
            bench_path = root / "llama-bench.exe"
            model_path.write_bytes(b"synthetic model")
            bench_path.write_bytes(b"synthetic executable")
            manifest = valid_manifest()
            manifest["budget"]["max_output_bytes"] = 2
            manifest["workload"]["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
            manifest["reference"]["llama_bench_sha256"] = hashlib.sha256(bench_path.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with patch.object(runner, "ROOT", root), \
                    patch.object(runner, "verify_manifest_committed"), \
                    patch.object(runner, "host_inventory", return_value={
                        "project_git_commit": "abc123", "project_worktree_clean": True,
                    }), \
                    patch.object(runner.shutil, "which", return_value=None), \
                    patch.object(runner.subprocess, "run", return_value=SimpleNamespace(
                        stdout=b"output exceeds limit", stderr=b"", returncode=0
                    )) as process:
                run_dir, summary = runner.run(
                    manifest_path, model_path, bench_path, root / "dist" / "synapse"
                )

            self.assertEqual(process.call_count, 1)
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(summary["raw_output_bytes_stored"], 0)
            first = summary["commands"][0]
            self.assertEqual(first["status"], "output_budget_exceeded")
            self.assertEqual(first["process_status"], "complete")
            self.assertFalse(first["stdout"]["stored"])
            self.assertTrue(all(not path.name.endswith((".stdout.txt", ".stderr.txt")) for path in run_dir.iterdir()))

    def test_run_refuses_dirty_worktree_before_invoking_benchmark(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            root.mkdir()
            model_path = root / "model.gguf"
            bench_path = root / "llama-bench.exe"
            model_path.write_bytes(b"synthetic model")
            bench_path.write_bytes(b"synthetic executable")
            manifest = valid_manifest()
            manifest["workload"]["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
            manifest["reference"]["llama_bench_sha256"] = hashlib.sha256(bench_path.read_bytes()).hexdigest()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with patch.object(runner, "ROOT", root), \
                    patch.object(runner, "verify_manifest_committed"), \
                    patch.object(runner, "host_inventory", return_value={
                        "project_git_commit": "abc123", "project_worktree_clean": False,
                    }), \
                    patch.object(runner.shutil, "which", return_value=None), \
                    patch.object(runner.subprocess, "run") as process:
                with self.assertRaisesRegex(ValueError, "worktree must be clean"):
                    runner.run(manifest_path, model_path, bench_path, root / "dist" / "synapse")

            process.assert_not_called()
            self.assertFalse((root / "dist" / "synapse").exists())

    def test_registered_package_mismatch_halts_before_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, bench, library = (root / name for name in ("model.gguf", "bench.exe", "ggml.dll"))
            for path in (model, bench, library):
                path.write_bytes(b"synthetic")
            manifest = valid_manifest()
            manifest["workload"]["model_sha256"] = runner.sha256_file(model)
            manifest["reference"]["llama_bench_sha256"] = runner.sha256_file(bench)
            manifest["reference"]["packaged_build_files"] = [{"path": library.name, "sha256": "0" * 64}]
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(runner, "verify_manifest_committed"), patch.object(runner, "host_inventory") as inventory:
                with self.assertRaisesRegex(ValueError, "packaged build file verification failed"):
                    runner.run(manifest_path, model, bench, root / "output")
            inventory.assert_not_called()
            self.assertFalse((root / "output").exists())

    def test_manifest_must_match_file_committed_at_head(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "experiments" / "preregistration" / "manifest.json"
            manifest_path.parent.mkdir(parents=True)
            manifest_bytes = b'{"status":"preregistered"}\n'
            manifest_path.write_bytes(manifest_bytes)
            with patch.object(runner, "ROOT", root), patch.object(
                runner.subprocess, "run", return_value=SimpleNamespace(
                    returncode=0, stdout=manifest_bytes, stderr=b""
                ),
            ) as git_show:
                runner.verify_manifest_committed(manifest_path, manifest_bytes)
            self.assertEqual(git_show.call_args.args[0], [
                "git", "show", "HEAD:experiments/preregistration/manifest.json"
            ])

            with patch.object(runner, "ROOT", root), patch.object(
                runner.subprocess, "run", return_value=SimpleNamespace(
                    returncode=0, stdout=b'{"status":"draft"}\n', stderr=b""
                ),
            ):
                with self.assertRaisesRegex(ValueError, "exactly match"):
                    runner.verify_manifest_committed(manifest_path, manifest_bytes)

            with tempfile.TemporaryDirectory() as outside:
                external_path = Path(outside) / "manifest.json"
                external_path.write_bytes(manifest_bytes)
                with patch.object(runner, "ROOT", root):
                    with self.assertRaisesRegex(ValueError, "inside the project"):
                        runner.verify_manifest_committed(external_path, manifest_bytes)

    def test_host_inventory_binds_project_commit_and_recorded_hardware_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory_path = root / "experiments" / "inventory" / "host-2026-12-14.json"
            inventory_path.parent.mkdir(parents=True)
            inventory_bytes = b'{"evidence_class":"inventory","gpu":"synthetic"}\n'
            inventory_path.write_bytes(inventory_bytes)
            bench_path = root / "llama-bench.exe"
            bench_path.write_bytes(b"synthetic executable")
            command_results = [
                SimpleNamespace(returncode=0, stdout="abc123\n", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout='{"hardware_benchmark":false}', stderr=""),
            ]
            with (patch.object(runner, "ROOT", root),
                  patch.object(runner.subprocess, "run", side_effect=command_results) as run,
                  patch.object(runner.platform, "platform", return_value="synthetic"),
                  patch.object(runner.platform, "processor", return_value="synthetic CPU")):
                inventory = runner.host_inventory(bench_path)

        self.assertEqual([call.args[0] for call in run.call_args_list],
                         [["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain"],
                          [runner.sys.executable, str(root / "synapse.py"), "doctor"]])
        self.assertEqual(inventory["processor"], "synthetic CPU")
        self.assertEqual(inventory["project_git_commit"], "abc123")
        self.assertTrue(inventory["project_worktree_clean"])
        self.assertEqual(inventory["recorded_host_inventory"]["sha256"], hashlib.sha256(inventory_bytes).hexdigest())
        self.assertEqual(inventory["recorded_host_inventory_snapshot"]["gpu"], "synthetic")

    def test_json_precision_and_warmup_configuration_are_explicit(self):
        manifest = valid_manifest()
        manifest["commands"][0]["argv"][-1] = "md"
        with self.assertRaisesRegex(ValueError, "JSON output"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        manifest["commands"][0]["argv"][manifest["commands"][0]["argv"].index("-b") + 1] = "2"
        with self.assertRaisesRegex(ValueError, "warm-up and measurement argv"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        manifest["commands"][0]["argv"].remove("--no-warmup")
        with self.assertRaisesRegex(ValueError, "external warm-up commands require"):
            validate_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
