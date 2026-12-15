#!/usr/bin/env python3
"""Compare normalized fixed-token outputs; this does not certify scientific quality."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from benchmarks.check_fixed_token_input import check_fixed_token_input
from benchmarks.run_frozen_matrix import sha256_file, validate_manifest


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: %s" % key)
        result[key] = value
    return result


def _constant(value):
    raise ValueError("non-finite JSON constant: %s" % value)


def _finite(value):
    try:
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_identifiers(identifiers, key):
    if not isinstance(identifiers, list) or not identifiers:
        raise ValueError("%s must be a non-empty array" % key)
    if not all(type(item) in (str, int) and str(item).strip() for item in identifiers):
        raise ValueError("%s must contain non-empty string or integer identifiers" % key)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("%s identifiers must be unique" % key)


def _validate(document, backend):
    if not isinstance(document, dict) or document.get("schema") != "m01-fixed-token-output/draft":
        raise ValueError("unsupported normalized output schema")
    if document.get("backend") != backend:
        raise ValueError("expected %s backend" % backend)
    for key in ("manifest_sha256", "input_sha256", "model_sha256", "executable_sha256", "raw_output_sha256"):
        value = document.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("%s must be a lowercase SHA-256 digest" % key)
    for key in ("configuration_id", "invocation_id", "quantity", "dtype"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            raise ValueError("%s must be a non-empty string" % key)
    if document.get("axes") != ["position", "component"]:
        raise ValueError("axes must be position, component")
    for key in ("positions", "components"):
        _validate_identifiers(document.get(key), key)
    values = document.get("values")
    if not isinstance(values, list) or len(values) != len(document["positions"]):
        raise ValueError("values must match the position axis")
    for row in values:
        if not isinstance(row, list) or len(row) != len(document["components"]) or not all(_finite(value) for value in row):
            raise ValueError("values must be rectangular finite numeric data")


def _validate_scopes(scopes, cpu, cuda):
    keys = ("configuration_id", "quantity", "dtype", "positions", "components")
    if not isinstance(scopes, list) or not scopes:
        raise ValueError("fixed_token_scopes must be a non-empty list")
    ids = set()
    for scope in scopes:
        if not isinstance(scope, dict) or set(scope) != set(keys):
            raise ValueError("each fixed token scope must contain exactly the registered scope fields")
        for key in keys[:3]:
            if not isinstance(scope[key], str) or not scope[key].strip():
                raise ValueError("fixed token scope %s must be a non-empty string" % key)
        for key in keys[3:]:
            _validate_identifiers(scope[key], "fixed token scope " + key)
        if scope["configuration_id"] in ids:
            raise ValueError("fixed_token_scopes configuration IDs must be unique")
        ids.add(scope["configuration_id"])
    if not isinstance(cpu, dict) or not isinstance(cuda, dict) or cpu.get("configuration_id") != cuda.get("configuration_id"):
        raise ValueError("CPU and CUDA configuration IDs must match")
    matches = [scope for scope in scopes if scope["configuration_id"] == cpu.get("configuration_id")]
    if len(matches) != 1:
        raise ValueError("no registered scope for configuration")
    for document, backend in ((cpu, "cpu"), (cuda, "cuda")):
        if document.get("axes") != ["position", "component"]:
            raise ValueError("%s artifact axes must be position, component" % backend)
        for key in keys[3:]:
            _validate_identifiers(document.get(key), key)
        for key in keys:
            if document.get(key) != matches[0][key]:
                raise ValueError("%s artifact differs from registered fixed token scope %s" % (backend, key))


def compare_outputs(cpu, cuda, *, atol, rtol, max_violations=20):
    """Return a descriptive comparison; malformed or incompatible data is inconclusive."""
    report = {"status": "inconclusive", "scientific_acceptance": "unverified", "errors": [],
              "elements_compared": 0, "violations": 0, "max_absolute_error": None,
              "first_violations": [], "atol": None, "rtol": None}
    try:
        if not _finite(atol) or not _finite(rtol) or atol < 0 or rtol < 0:
            raise ValueError("atol and rtol must be finite and non-negative")
        report.update(atol=atol, rtol=rtol)
        if not isinstance(max_violations, int) or isinstance(max_violations, bool) or max_violations < 0:
            raise ValueError("max_violations must be a non-negative integer")
        _validate(cpu, "cpu")
        _validate(cuda, "cuda")
        if cpu["invocation_id"] == cuda["invocation_id"]:
            raise ValueError("paired outputs must identify distinct invocations")
        for key in ("manifest_sha256", "input_sha256", "model_sha256", "executable_sha256",
                    "configuration_id", "quantity", "dtype", "axes", "positions", "components"):
            if cpu[key] != cuda[key]:
                raise ValueError("paired outputs differ in %s" % key)
        for i, cpu_row in enumerate(cpu["values"]):
            for j, reference in enumerate(cpu_row):
                observed = cuda["values"][i][j]
                error = abs(observed - reference)
                limit = atol + rtol * abs(reference)
                if not _finite(error) or not _finite(limit):
                    raise ValueError("comparison arithmetic is non-finite")
                report["elements_compared"] += 1
                report["max_absolute_error"] = max(report["max_absolute_error"] or 0, error)
                if error > limit:
                    report["violations"] += 1
                    if len(report["first_violations"]) < max_violations:
                        report["first_violations"].append({"position": cpu["positions"][i],
                            "component": cpu["components"][j], "cpu": reference, "cuda": observed,
                            "absolute_error": error, "limit": limit})
        report["status"] = "fail" if report["violations"] else "pass"
    except (ValueError, OverflowError) as exc:
        report["errors"].append(str(exc))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu")
    parser.add_argument("cuda")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--manifest")
    parser.add_argument("--input-file", help="fixed-token schedule whose exact bytes match the manifest")
    parser.add_argument("--cpu-raw", help="retained raw CPU output")
    parser.add_argument("--cuda-raw", help="retained raw CUDA output")
    args = parser.parse_args(argv)
    if args.input_file is not None and not args.manifest:
        parser.error("--input-file requires --manifest")
    if args.manifest and (args.atol is not None or args.rtol is not None):
        parser.error("--manifest cannot be combined with --atol or --rtol")
    if not args.manifest and (args.atol is None or args.rtol is None):
        parser.error("provide --manifest or both --atol and --rtol")
    tolerance_source = "manifest" if args.manifest else "explicit"
    scope_status = "undeclared"
    input_verification = {"status": "not_applicable" if not args.manifest else "declaration_only",
                          "backend_consumption": "unverified", "input_sha256": None, "phases": None}
    check_raw = args.cpu_raw is not None or args.cuda_raw is not None
    raw_verification = {"status": "unverified" if check_raw else "declaration_only",
                        "cpu_sha256": None, "cuda_sha256": None,
                        "limit": "Hashes bind supplied bytes to artifact declarations; normalization and execution remain unverified."}
    if args.input_file is not None:
        input_verification["status"] = "unverified"
    try:
        raw_cpu = Path(args.cpu).read_bytes()
        raw_cuda = Path(args.cuda).read_bytes()
        cpu = json.loads(raw_cpu.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
        cuda = json.loads(raw_cuda.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
        if check_raw:
            if args.cpu_raw is None or args.cuda_raw is None:
                raise ValueError("both --cpu-raw and --cuda-raw are required")
            cpu_raw_hash = sha256_file(Path(args.cpu_raw))
            cuda_raw_hash = sha256_file(Path(args.cuda_raw))
            raw_verification.update(cpu_sha256=cpu_raw_hash, cuda_sha256=cuda_raw_hash)
            if (not isinstance(cpu, dict) or not isinstance(cuda, dict)
                    or cpu.get("raw_output_sha256") != cpu_raw_hash or cuda.get("raw_output_sha256") != cuda_raw_hash):
                raw_verification["status"] = "mismatch"
                raise ValueError("raw output SHA-256 differs from normalized artifact")
            raw_verification["status"] = "checked"
        if args.manifest:
            raw_manifest = Path(args.manifest).read_bytes()
            manifest = validate_manifest(json.loads(
                raw_manifest.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant))
            digest = hashlib.sha256(raw_manifest).hexdigest()
            if not isinstance(cpu, dict) or not isinstance(cuda, dict) or any(
                document.get("manifest_sha256") != digest for document in (cpu, cuda)
            ):
                raise ValueError("manifest SHA-256 must match both normalized artifacts")
            protocol = manifest["protocol"]
            if args.input_file is not None:
                checked = check_fixed_token_input(args.input_file)
                input_verification.update(input_sha256=checked["input_sha256"], phases=checked["phases"])
                if checked["input_sha256"] != protocol.get("fixed_token_input_sha256"):
                    raise ValueError("input file SHA-256 must match the manifest")
                input_verification["status"] = "artifact_checked"
            for key, expected in (
                ("model_sha256", manifest["workload"]["model_sha256"]),
                ("input_sha256", protocol.get("fixed_token_input_sha256")),
                ("executable_sha256", protocol.get("fixed_token_executable_sha256")),
            ):
                if any(document.get(key) != expected for document in (cpu, cuda)):
                    raise ValueError("%s must match the manifest" % key)
            tolerances = protocol.get("fixed_token_tolerances")
            if not isinstance(tolerances, dict) or "atol" not in tolerances or "rtol" not in tolerances:
                raise ValueError("manifest needs protocol.fixed_token_tolerances with atol and rtol")
            atol, rtol = tolerances["atol"], tolerances["rtol"]
            if "fixed_token_scopes" in protocol:
                scope_status = "unverified"
                _validate_scopes(protocol["fixed_token_scopes"], cpu, cuda)
                scope_status = "matched"
        else:
            atol, rtol = args.atol, args.rtol
        report = compare_outputs(cpu, cuda, atol=atol, rtol=rtol)
        report["cpu_artifact_sha256"] = hashlib.sha256(raw_cpu).hexdigest()
        report["cuda_artifact_sha256"] = hashlib.sha256(raw_cuda).hexdigest()
        if args.manifest:
            report["manifest_sha256"] = digest
    except (OSError, UnicodeError, ValueError) as exc:
        report = {"status": "inconclusive", "scientific_acceptance": "unverified", "errors": [str(exc)]}
    report["tolerance_source"] = tolerance_source
    report["input_verification"] = input_verification
    report["raw_output_verification"] = raw_verification
    if args.manifest:
        report["scope_status"] = scope_status
        report["scope_limit"] = "Declared configuration and output descriptors only. Execution provenance is unverified."
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"pass": 0, "fail": 1, "inconclusive": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
