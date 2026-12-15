"""Capture consecutive NVML placebo windows without launching a GPU worker."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns, sleep

from benchmarks.capture_phase_energy import Counter, INTERVAL


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def sample(counter, phase):
    item = counter.query(phase)
    value = Utilization()
    start = perf_counter_ns()
    status = counter.dll.nvmlDeviceGetUtilizationRates(counter.handle, ctypes.byref(value))
    end = perf_counter_ns()
    item["utilization_percent"] = {"start_ns": start, "end_ns": end, "status": status,
                                   "gpu": value.gpu if status == 0 else None,
                                   "memory": value.memory if status == 0 else None}
    return item


def capture(directory, pci):
    directory = Path(directory)
    directory.mkdir(parents=False, exist_ok=False)
    dll_path = Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"
    digest = hashlib.sha256(dll_path.read_bytes()).hexdigest()
    counter = Counter(dll_path, pci)
    try:
        counter.dll.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(Utilization)]
        driver = counter.version()
        for index in range(12):
            later_seconds = 6 if index % 2 == 0 else 15
            report = {"schema": "synapse-nvml-no-worker-pair/0.1", "pair": index + 1,
                      "pci": pci, "driver": driver, "nvml_sha256": digest,
                      "preceding_seconds": 6, "later_seconds": later_seconds, "samples": [],
                      "status": "incomplete"}
            try:
                for name, seconds in (("preceding", 6), ("later", later_seconds)):
                    start = perf_counter_ns()
                    report[name + "_start_ns"] = start
                    deadline = start + seconds * 1_000_000_000
                    while True:
                        report["samples"].append(sample(counter, name))
                        now = perf_counter_ns()
                        if now >= deadline:
                            break
                        sleep(min(INTERVAL, (deadline - now) / 1e9))
                    report[name + "_end_ns"] = perf_counter_ns()
                report["driver_after"] = counter.version()
                report["status"] = "captured"
            except Exception as error:
                report["error"] = str(error)
                raise
            finally:
                path = directory / f"pair-{index + 1:02d}.json"
                with path.open("x", encoding="utf-8", newline="\n") as file:
                    json.dump(report, file, indent=2, allow_nan=False)
                    file.write("\n")
    finally:
        counter.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pci", default="00000000:01:00.0")
    args = parser.parse_args(argv)
    try:
        capture(args.directory, args.pci)
    except (OSError, RuntimeError, ValueError, AttributeError) as error:
        print(json.dumps({"status": "incomplete", "reason": str(error)}))
        return 2
    print(json.dumps({"status": "captured", "pairs": 12, "directory": str(args.directory)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
