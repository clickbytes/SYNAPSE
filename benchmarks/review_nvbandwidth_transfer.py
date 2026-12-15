"""Review pinned nvbandwidth unidirectional host-device JSON descriptively."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from benchmarks.verify_captured_run import _decode_json


_SELECTORS = {f"{direction}_memcpy_{engine}" for direction in ("host_to_device", "device_to_host")
              for engine in ("ce", "sm")}
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def review_transfer_output(raw_bytes, testcase, device_index, *, returncode):
    """Review one reported matrix cell; no claim of execution or provenance."""
    report = {"schema": "synapse-nvbandwidth-host-device-review/0.1", "status": "invalid",
              "output_sha256": None, "testcase": testcase if isinstance(testcase, str) else None,
              "device_index": device_index if type(device_index) is int else None,
              "returncode_reported": returncode if type(returncode) is int else None,
              "declared_testcase_status": None, "reported_value": None, "value_gb_per_second": None,
              "device_declaration": None, "reason": None, "scientific_acceptance": "unverified",
              "limitations": ["Reported output is descriptive; execution, device identity and build provenance are unverified.",
                              "Requested buffer size need not equal effective SM copy size; raw event times are not supplied."]}
    try:
        if not isinstance(raw_bytes, bytes):
            raise ValueError("raw output must be bytes")
        report["output_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        if not isinstance(testcase, str) or testcase not in _SELECTORS:
            raise ValueError("unsupported testcase")
        if type(device_index) is not int or device_index < 0:
            raise ValueError("device index must be a nonnegative integer")
        if returncode is not None and type(returncode) is not int:
            raise ValueError("returncode must be an integer or null")
        document = _decode_json(raw_bytes, "nvbandwidth output")
        if not isinstance(document, dict) or not isinstance(document.get("nvbandwidth"), dict):
            raise ValueError("invalid nvbandwidth JSON root")
        root = document["nvbandwidth"]
        if "error" in root:
            report.update(status="incomplete", reason="tool reported a root error")
            return report
        cases = root.get("testcases")
        if cases is None:
            report.update(status="incomplete", reason="testcase results missing")
            return report
        if not isinstance(cases, list) or not all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in cases):
            raise ValueError("invalid testcase list")
        matches = [item for item in cases if item["name"] == testcase]
        if not matches:
            report.update(status="incomplete", reason="requested testcase missing")
            return report
        if len(matches) != 1:
            raise ValueError("duplicate requested testcase")
        case = matches[0]
        status = case.get("status")
        report["declared_testcase_status"] = status if isinstance(status, str) else None
        if status not in ("Passed", "Running", "Waived", "Not Found", "Error", "ERROR"):
            raise ValueError("unknown testcase status")
        if "error" in case or status != "Passed":
            report.update(status="incomplete", reason="testcase did not report a clean pass")
            return report
        devices = root.get("GPU Device list")
        matrix = case.get("bandwidth_matrix")
        if (not isinstance(devices, list) or not devices or not all(isinstance(item, str) and item.startswith(f"{i}: ")
                for i, item in enumerate(devices)) or device_index >= len(devices)
                or not isinstance(matrix, list) or len(matrix) != 1 or not isinstance(matrix[0], list)
                or len(matrix[0]) != len(devices)):
            raise ValueError("invalid device list or host-device matrix")
        engine = testcase.rsplit("_", 1)[1].upper()
        arrow = "->" if testcase.startswith("host_to_device") else "<-"
        if case.get("bandwidth_description") != f"memcpy {engine} CPU(row) {arrow} GPU(column) bandwidth (GB/s)":
            raise ValueError("testcase description differs from pinned format")
        report["device_declaration"] = devices[device_index]
        for value in matrix[0]:
            if value == "N/A":
                continue
            if not isinstance(value, str) or not _NUMBER.fullmatch(value):
                raise ValueError("invalid matrix value")
            number = float(value)
            if not math.isfinite(number) or number <= 0:
                raise ValueError("matrix value must be positive and finite")
        selected = matrix[0][device_index]
        if selected == "N/A":
            report.update(status="incomplete", reason="selected matrix cell unavailable")
            return report
        report["reported_value"] = selected
        if returncode != 0:
            report.update(status="incomplete", reason="successful process exit is not established")
            return report
        report.update(status="complete", value_gb_per_second=float(selected), reason="requested cell is reported by the tool")
    except (ValueError, TypeError, OverflowError) as exc:
        report["reason"] = str(exc)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="retained nvbandwidth JSON output")
    parser.add_argument("testcase", help="unidirectional host-device testcase")
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument("--returncode", type=int, default=None)
    args = parser.parse_args(argv)
    try:
        raw = Path(args.output).read_bytes()
    except OSError as exc:
        parser.error(str(exc))
    report = review_transfer_output(raw, args.testcase, args.device_index, returncode=args.returncode)
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"complete": 0, "incomplete": 1, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
