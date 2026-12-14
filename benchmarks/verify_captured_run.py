#!/usr/bin/env python3
"""Check captured llama-bench artifacts against their frozen run manifest."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PureWindowsPath

from benchmarks.analyze_llama_bench_json import reject_nonstandard_constant, summarize_rows
from benchmarks.run_frozen_matrix import validate_manifest


REPORT_SCHEMA = "synapse-captured-run-verification/0.1"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
GIT_PREFIX = re.compile(r"^[0-9a-f]{7,40}$")
MEASUREMENT_FIELDS = {
    "n_prompt": "-p",
    "n_gen": "-n",
    "n_depth": "-d",
    "n_threads": "-t",
    "n_batch": "-b",
    "n_ubatch": "-ub",
    "n_gpu_layers": "-ngl",
}


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key: %s" % key)
        result[key] = value
    return result


def _decode_json(raw, label):
    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_constant=reject_nonstandard_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except UnicodeDecodeError as exc:
        raise ValueError("%s must be UTF-8 JSON" % label) from exc


def _hash_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _direct_file(root, relative_path):
    """Resolve one stored artifact, requiring a relative direct child of root."""
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("stored artifact path must be a non-empty relative path")
    candidate = Path(relative_path)
    if candidate.is_absolute() or PureWindowsPath(relative_path).is_absolute():
        raise ValueError("stored artifact path must be relative")
    if candidate.name in ("", ".", "..") or candidate.parent != Path("."):
        raise ValueError("stored artifact path must name a direct file in the run directory")
    resolved_root = root.resolve()
    resolved_path = (resolved_root / candidate).resolve(strict=True)
    if resolved_path.parent != resolved_root:
        raise ValueError("stored artifact path resolves outside the run directory")
    if not resolved_path.is_file():
        raise ValueError("stored artifact is not a regular file")
    return resolved_path


def _command_scalar(argv, flag):
    positions = [index for index, value in enumerate(argv) if value == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise ValueError("registered command must contain exactly one %s value" % flag)
    try:
        return int(argv[positions[0] + 1])
    except (TypeError, ValueError) as exc:
        raise ValueError("registered command %s value must be an integer" % flag) from exc


def _model_basename(path_value):
    if not isinstance(path_value, str) or not path_value.strip():
        return None
    return path_value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def verify_run(run_dir):
    """Verify captured files without changing them or certifying physical evidence.

    `failed` means an integrity or consistency check found a contradiction.
    `unverified` means the checked artifacts are consistent, while provenance,
    placement, or other scientific gates remain outside this tool's scope.
    """
    root = Path(run_dir)
    report = {
        "schema": REPORT_SCHEMA,
        "status": "unverified",
        "checks_passed": True,
        "checks_scope": "Captured artifact consistency only",
        "scientific_acceptance": "unverified",
        "evidence_class": None,
        "placement": "unverified",
        "numerical_quality": "unverified",
        "checks": {},
        "errors": [],
        "unresolved": [],
    }

    def passed(name, detail):
        report["checks"][name] = {"status": "pass", "detail": detail}

    def failed(name, detail):
        report["checks"][name] = {"status": "fail", "detail": detail}
        report["errors"].append("%s: %s" % (name, detail))
        report["checks_passed"] = False

    def unresolved(name, detail):
        report["checks"][name] = {"status": "unverified", "detail": detail}
        report["unresolved"].append("%s: %s" % (name, detail))
        report["checks_passed"] = False

    try:
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("run directory is not a directory")
    except (OSError, ValueError) as exc:
        failed("run_directory", str(exc))
        report["status"] = "failed"
        return report

    artifacts = {}
    for name in ("manifest.json", "run.json", "host-inventory.json"):
        try:
            path = _direct_file(root, name)
            artifacts[name] = path.read_bytes()
            passed("artifact_" + name.replace(".", "_"), "file is present under the run directory")
        except (OSError, ValueError) as exc:
            if name == "host-inventory.json":
                unresolved("artifact_host_inventory", str(exc))
            else:
                failed("artifact_" + name.replace(".", "_"), str(exc))

    manifest = None
    if "manifest.json" in artifacts:
        manifest_bytes = artifacts["manifest.json"]
        try:
            manifest = validate_manifest(_decode_json(manifest_bytes, "manifest.json"))
            passed("manifest_valid", "copied manifest passes validate_manifest")
        except (ValueError, TypeError, AttributeError) as exc:
            failed("manifest_valid", str(exc))

    run_summary = None
    if "run.json" in artifacts:
        try:
            run_summary = _decode_json(artifacts["run.json"], "run.json")
            if not isinstance(run_summary, dict):
                raise ValueError("run.json must contain an object")
            passed("run_json_valid", "run.json is strict UTF-8 JSON object data")
        except (ValueError, TypeError) as exc:
            run_summary = None
            failed("run_json_valid", str(exc))

    inventory = None
    if "host-inventory.json" in artifacts:
        try:
            inventory = _decode_json(artifacts["host-inventory.json"], "host-inventory.json")
            if not isinstance(inventory, dict):
                raise ValueError("host-inventory.json must contain an object")
            passed("host_inventory_valid", "host inventory is strict UTF-8 JSON object data")
        except (ValueError, TypeError) as exc:
            inventory = None
            failed("host_inventory_valid", str(exc))

    if run_summary is not None:
        if run_summary.get("schema") != "synapse-benchmark-run/0.2":
            failed("run_schema", "run.json schema is not synapse-benchmark-run/0.2")
        else:
            passed("run_schema", "run.json schema is supported")
        if run_summary.get("status") != "complete":
            failed("run_status", "run status must be complete for verification")
        else:
            passed("run_status", "runner recorded complete process execution")
        if run_summary.get("evidence_class") is not None:
            failed("source_evidence_class", "raw run evidence_class must remain null")
        else:
            passed("source_evidence_class", "raw run does not claim an evidence class")

    if manifest is not None and run_summary is not None:
        manifest_digest = _hash_bytes(artifacts["manifest.json"])
        recorded_manifest_digest = run_summary.get("manifest_sha256")
        if recorded_manifest_digest == manifest_digest:
            passed("manifest_sha256", "run.json hash matches the copied manifest bytes")
        else:
            failed("manifest_sha256", "run.json hash does not match the copied manifest bytes")

        if run_summary.get("iteration_id") == manifest["iteration_id"]:
            passed("iteration_id", "run and manifest iteration IDs match")
        else:
            failed("iteration_id", "run iteration ID differs from the manifest")
        if run_summary.get("question_id") == manifest["question_id"]:
            passed("question_id", "run and manifest question IDs match")
        else:
            failed("question_id", "run question ID differs from the manifest")

        expected_model_digest = manifest["workload"]["model_sha256"]
        recorded_model_digest = run_summary.get("model_sha256")
        if recorded_model_digest == expected_model_digest:
            passed("model_sha256", "run model hash matches the manifest")
        else:
            failed("model_sha256", "run model hash differs from the manifest")

        if inventory is not None:
            expected_executable_digest = manifest["reference"]["llama_bench_sha256"]
            if inventory.get("llama_bench_executable_sha256") == expected_executable_digest:
                passed("executable_sha256", "host inventory executable hash matches the manifest")
            else:
                failed("executable_sha256", "host inventory executable hash differs from the manifest")
            expected_files = manifest["reference"].get("packaged_build_files")
            if expected_files is not None:
                packaged = inventory.get("packaged_build_files")
                if packaged is None:
                    unresolved("packaged_build_files", "registered launch check report is missing")
                elif not _matches_package_report(packaged, expected_files):
                    failed("packaged_build_files", "launch report does not match registered file hashes")
                else:
                    passed("packaged_build_files", "recorded launch checks match the registered file hashes")

        _verify_commands(root, manifest, run_summary, report, passed, failed, unresolved)

    report["status"] = "failed" if report["errors"] else "unverified"
    return report


def _matches_package_report(report, expected_files):
    if (not isinstance(report, dict) or report.get("schema") != "synapse-build-file-verification/draft"
            or report.get("status") != "pass" or not isinstance(report.get("files"), list)):
        return False
    files = report["files"]
    return len(files) == len(expected_files) and all(
        isinstance(expected, dict) and isinstance(item, dict)
        and isinstance(expected.get("path"), str)
        and isinstance(expected.get("sha256"), str) and SHA256.fullmatch(expected["sha256"])
        and item.get("path") == expected["path"]
        and item.get("expected_sha256") == expected["sha256"]
        and item.get("observed_sha256") == expected["sha256"]
        and item.get("status") == "pass" and item.get("error") is None
        for expected, item in zip(expected_files, files)
    )


def _verify_commands(root, manifest, run_summary, report, passed, failed, unresolved):
    expected_commands = manifest["commands"]
    actual_commands = run_summary.get("commands")
    if not isinstance(actual_commands, list):
        failed("commands", "run.json commands must be an array")
        return
    if len(actual_commands) != len(expected_commands):
        failed("commands_count", "run.json command count differs from the manifest")
    else:
        passed("commands_count", "run.json has the manifest command count")

    model_path = run_summary.get("model_path_local")
    model_name = _model_basename(model_path)
    if model_name is None:
        unresolved("model_path_local", "run.json does not contain a usable local model path")
    else:
        passed("model_path_local", "a local model basename is available for output identity checks")

    executable_paths = set()
    stored_bytes = 0
    used_paths = [root / name for name in ("manifest.json", "run.json", "host-inventory.json")
                  if (root / name).is_file()]
    measurement_count = 0
    for index, expected in enumerate(expected_commands):
        if index >= len(actual_commands):
            continue
        actual = actual_commands[index]
        label = "command_%d" % (index + 1)
        if not isinstance(actual, dict):
            failed(label, "command entry must be an object")
            continue
        identity_fields = ("id", "cell", "backend", "phase")
        identity_matches = all(actual.get(field) == expected[field] for field in identity_fields)
        if identity_matches:
            passed(label + "_identity", "ID, cell, backend and phase match manifest order")
        else:
            failed(label + "_identity", "ID, cell, backend or phase differs from manifest order")

        if actual.get("status") != "complete" or actual.get("process_status") != "complete":
            failed(label + "_status", "command status and process_status must both be complete")
        elif type(actual.get("returncode")) is not int or actual["returncode"] != 0:
            failed(label + "_returncode", "command must have integer returncode 0")
        else:
            passed(label + "_status", "command completed with returncode 0")

        expected_repetitions = (
            1 if expected["phase"] == "warmup" else manifest["protocol"]["repetitions"]
        )
        if type(actual.get("llama_bench_repetitions")) is int and actual["llama_bench_repetitions"] == expected_repetitions:
            passed(label + "_repetitions", "recorded repetition count matches manifest")
        else:
            failed(label + "_repetitions", "recorded repetition count differs from manifest")

        argv = actual.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
            failed(label + "_argv", "recorded argv must be a non-empty string list")
            executable = None
        else:
            executable = argv[0]
            executable_paths.add(executable)
            if model_name is None:
                unresolved(label + "_argv", "cannot compare arguments without model_path_local")
            else:
                expected_tail = [arg.replace("{model}", model_path) for arg in expected["argv"]]
                if argv[1:] == expected_tail:
                    passed(label + "_argv", "recorded arguments match frozen manifest substitution")
                else:
                    failed(label + "_argv", "recorded arguments differ from manifest substitution")

        for stream_name in ("stdout", "stderr"):
            metadata = actual.get(stream_name)
            stream_label = label + "_" + stream_name
            if not isinstance(metadata, dict):
                unresolved(stream_label, "stream metadata is missing")
                continue
            if metadata.get("stored") is not True:
                unresolved(stream_label, "raw stream was not retained")
                continue
            if not SHA256.fullmatch(str(metadata.get("sha256", ""))):
                failed(stream_label, "stored stream hash must be lowercase SHA-256")
                continue
            if type(metadata.get("bytes")) is not int or metadata["bytes"] < 0:
                failed(stream_label, "stored stream byte count must be a non-negative integer")
                continue
            try:
                path = _direct_file(root, metadata.get("path"))
                if any(path.samefile(previous) for previous in used_paths):
                    raise ValueError("stored stream reuses another artifact file")
                used_paths.append(path)
                raw = path.read_bytes()
            except (OSError, ValueError) as exc:
                failed(stream_label, str(exc))
                continue
            stored_bytes += len(raw)
            if len(raw) != metadata["bytes"]:
                failed(stream_label, "stored stream byte count does not match file")
                continue
            if _hash_bytes(raw) != metadata["sha256"]:
                failed(stream_label, "stored stream hash does not match file")
                continue
            passed(stream_label, "stored stream path, byte count and hash match")

            if expected["phase"] == "measurement" and stream_name == "stdout":
                measurement_count += 1
                _verify_measurement(raw, expected, manifest, model_path, label, passed, failed, unresolved)

    if len(executable_paths) > 1:
        failed("executable_path_consistency", "commands record different executable paths")
    elif len(executable_paths) == 1:
        passed("executable_path_consistency", "all recorded commands use one executable path")
    else:
        unresolved("executable_path_consistency", "no command contains a recorded executable path")

    if measurement_count != sum(1 for command in expected_commands if command["phase"] == "measurement"):
        unresolved("measurement_outputs", "one or more measurement stdout files were not verified")
    else:
        passed("measurement_outputs", "each registered measurement stdout was checked")

    recorded_stored_bytes = run_summary.get("raw_output_bytes_stored")
    if type(recorded_stored_bytes) is int and recorded_stored_bytes == stored_bytes:
        passed("raw_output_bytes_stored", "run byte total matches retained stdout and stderr files")
    elif recorded_stored_bytes is None:
        unresolved("raw_output_bytes_stored", "run.json has no retained output byte total")
    else:
        failed("raw_output_bytes_stored", "run byte total differs from retained stdout and stderr files")


def _verify_measurement(raw, command, manifest, model_path, label, passed, failed, unresolved):
    model_name = _model_basename(model_path)
    try:
        rows = _decode_json(raw, label + " measurement stdout")
        if not isinstance(rows, list) or not rows:
            raise ValueError("measurement stdout must be a non-empty JSON row array")
        if len(rows) != 1:
            failed(label + "_row_count", "supported initial workload requires exactly one result row")
            return
        summaries = summarize_rows(
            rows, manifest["protocol"]["repetitions"],
            registered_revision=manifest["reference"]["llama_cpp_revision"],
        )
    except (ValueError, TypeError, KeyError) as exc:
        failed(label + "_measurement_json", str(exc))
        return
    passed(label + "_measurement_json", "strict JSON and registered repetition count validate")
    summary = summaries[0]
    warnings = summary["quality_checks"]["warnings"]
    if warnings:
        failed(label + "_quality_checks", "; ".join(warnings))
    else:
        passed(label + "_quality_checks", "analyzer reported no numerical consistency warnings")

    argv = command["argv"]
    if "-pg" in argv:
        unresolved(label + "_workload_shape", "combined -pg workloads are not supported by this verifier")
        return
    try:
        prompt = _command_scalar(argv, "-p")
        generation = _command_scalar(argv, "-n")
    except ValueError as exc:
        unresolved(label + "_workload_shape", str(exc))
        return
    if (prompt > 0) == (generation > 0):
        unresolved(label + "_workload_shape", "only pure prefill or pure decode workloads are supported")
        return
    passed(label + "_workload_shape", "registered workload is pure prefill or pure decode")

    expected_values = {}
    try:
        expected_values = {
            field: _command_scalar(argv, flag) for field, flag in MEASUREMENT_FIELDS.items()
        }
    except ValueError as exc:
        failed(label + "_manifest_workload", str(exc))
        return
    expected_values["n_prompt"] = prompt
    expected_values["n_gen"] = generation
    row = rows[0]
    if not isinstance(row, dict):
        failed(label + "_row_metadata", "result row must be an object")
        return

    missing = [field for field in expected_values if field not in row]
    if missing:
        unresolved(label + "_row_metadata", "result row lacks required workload metadata: " + ", ".join(missing))
    else:
        mismatches = []
        for field, expected_value in expected_values.items():
            actual_value = row[field]
            if type(actual_value) is not int:
                mismatches.append("%s is not an integer" % field)
            elif actual_value != expected_value:
                mismatches.append("%s=%s, expected %s" % (field, actual_value, expected_value))
        if mismatches:
            failed(label + "_row_metadata", "; ".join(mismatches))
        else:
            passed(label + "_row_metadata", "reported workload fields match manifest arguments")

    if model_name is None:
        unresolved(label + "_model_filename", "model basename is unavailable")
    elif row.get("model_filename") in (model_name, model_path):
        passed(label + "_model_filename", "reported model identity matches recorded path or basename")
    else:
        failed(label + "_model_filename", "reported model filename differs from local model basename")

    for field, flag in (("type_k", "-ctk"), ("type_v", "-ctv")):
        expected_type = argv[argv.index(flag) + 1]
        if field not in row:
            unresolved(label + "_" + field, "reported KV cache type is missing")
        elif row[field] != expected_type:
            failed(label + "_" + field, "reported KV cache type differs from manifest")
        else:
            passed(label + "_" + field, "reported KV cache type matches manifest")

    build_commit = row.get("build_commit")
    expected_commit = manifest["reference"]["llama_cpp_revision"]
    if not isinstance(build_commit, str) or not GIT_PREFIX.fullmatch(build_commit):
        unresolved(label + "_build_commit", "result row has no supported lowercase Git commit hash/prefix")
    elif build_commit == expected_commit:
        passed(label + "_build_commit", "result build commit exactly matches registered revision")
    elif len(build_commit) >= 7 and expected_commit.startswith(build_commit):
        unresolved(label + "_build_commit", "build commit is a matching prefix only; exact revision is unverified")
    else:
        failed(label + "_build_commit", "result build commit does not match registered revision")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="captured run directory containing manifest.json and run.json")
    args = parser.parse_args(argv)
    report = verify_run(args.run_dir)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
