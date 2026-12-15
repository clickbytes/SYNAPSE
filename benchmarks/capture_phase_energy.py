"""Retain bracketed NVML response samples around a bounded CUDA load step."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import perf_counter_ns, sleep


INTERVAL = 0.1


class Counter:
    def __init__(self, path, pci):
        self.dll = ctypes.WinDLL(str(path))
        self.handle = ctypes.c_void_p()
        c = ctypes
        self.dll.nvmlInit_v2.argtypes = []
        self.dll.nvmlShutdown.argtypes = []
        self.dll.nvmlDeviceGetHandleByPciBusId_v2.argtypes = [c.c_char_p, c.POINTER(c.c_void_p)]
        self.dll.nvmlSystemGetDriverVersion.argtypes = [c.c_char_p, c.c_uint]
        self.dll.nvmlDeviceGetTotalEnergyConsumption.argtypes = [c.c_void_p, c.POINTER(c.c_uint64)]
        self.dll.nvmlDeviceGetPowerUsage.argtypes = [c.c_void_p, c.POINTER(c.c_uint)]
        self.dll.nvmlDeviceGetTemperature.argtypes = [c.c_void_p, c.c_uint, c.POINTER(c.c_uint)]
        if self.dll.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit_v2 failed")
        if self.dll.nvmlDeviceGetHandleByPciBusId_v2(pci.encode("ascii"), c.byref(self.handle)) != 0:
            self.dll.nvmlShutdown()
            raise RuntimeError(f"NVML cannot resolve PCI device {pci}")

    def version(self):
        value = ctypes.create_string_buffer(96)
        status = self.dll.nvmlSystemGetDriverVersion(value, len(value))
        return value.value.decode("ascii") if status == 0 else None

    def query(self, phase):
        item = {"phase": phase}
        for name, function, value, args in (
            ("energy_mj", self.dll.nvmlDeviceGetTotalEnergyConsumption, ctypes.c_uint64(), ()),
            ("power_mw", self.dll.nvmlDeviceGetPowerUsage, ctypes.c_uint(), ()),
            ("temperature_c", self.dll.nvmlDeviceGetTemperature, ctypes.c_uint(), (0,)),
        ):
            before = perf_counter_ns()
            code = function(self.handle, *args, ctypes.byref(value))
            after = perf_counter_ns()
            item[name] = {"start_ns": before, "end_ns": after, "status": code,
                          "value": value.value if code == 0 else None}
        return item

    def close(self):
        self.dll.nvmlShutdown()


def read_messages(stream, queue):
    for line in stream:
        queue.put((perf_counter_ns(), line))
    queue.put((perf_counter_ns(), None))


def capture(exe, kind, seconds, output, pci):
    dll_path = Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"
    counter = Counter(dll_path, pci)
    argv = [str(exe), "--kind", kind, "--seconds", str(seconds)]
    report = {"schema": "synapse-nvml-load-step/0.1", "argv": argv, "pci": pci,
              "driver": counter.version(), "nvml_sha256": hashlib.sha256(dll_path.read_bytes()).hexdigest(),
              "executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "samples": [], "events": []}
    target = None
    samples = report["samples"]
    try:
        with output.with_suffix(".stderr").open("xb") as err:
            target = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                      text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW)
            queue = Queue()
            reader = Thread(target=read_messages, args=(target.stdout, queue), daemon=True)
            reader.start()

            def receive(expected, timeout, sample_phase=None):
                deadline = perf_counter_ns() + int(timeout * 1e9)
                while perf_counter_ns() < deadline:
                    try:
                        tick, line = queue.get(timeout=INTERVAL)
                    except Empty:
                        if sample_phase:
                            samples.append(counter.query(sample_phase))
                        continue
                    if line is None:
                        raise ValueError(f"worker ended before {expected}")
                    payload = json.loads(line)
                    report["events"].append({"received_ns": tick, "data": payload})
                    if payload.get("event") != expected:
                        raise ValueError(f"expected {expected}, got {payload.get('event')}")
                    return payload
                raise TimeoutError(f"deadline exceeded waiting for {expected}")

            ready = receive("ready", 15)
            if (ready["pci"].lower().split(":")[-2:] != pci.lower().split(":")[-2:]
                    or ready["kind"] != kind or ready["seconds"] != seconds):
                raise ValueError("worker identity or requested workload differs")
            for _ in range(60):
                samples.append(counter.query("preceding_no_worker_load"))
                sleep(INTERVAL)
            samples.append(counter.query("before_release"))
            report["release_ns"] = perf_counter_ns()
            target.stdin.write("go\n")
            target.stdin.flush()
            receive("started", 5)
            samples.append(counter.query("during_worker_window"))
            stopped = receive("stopped", seconds + 10, "during_worker_window")
            samples.append(counter.query("after_completion_before_validation"))
            if stopped["ops"] <= 0 or not seconds * 10**9 <= stopped["host_elapsed_ns"] <= (seconds + 0.25) * 10**9:
                raise ValueError("worker completion interval or work count invalid")
            target.stdin.write("check\n")
            target.stdin.flush()
            result = receive("result", 10)
            report["returncode"] = target.wait(timeout=10)
            if report["returncode"] or result.get("correct") is not True:
                raise ValueError("worker exit or output verification failed")
            report["driver_after"] = counter.version()
            report["status"] = "captured"
    except (OSError, EOFError, ValueError, KeyError, TimeoutError, subprocess.TimeoutExpired) as error:
        report["status"] = "incomplete"
        report["error"] = str(error)
    finally:
        if target and target.poll() is None:
            target.kill()
            target.wait()
        counter.close()
        with output.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
    return report["status"] == "captured"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("kind", choices=("compute", "copy"))
    parser.add_argument("seconds", type=int, choices=(6, 15))
    parser.add_argument("output", type=Path)
    parser.add_argument("--pci", default="00000000:01:00.0")
    args = parser.parse_args()
    raise SystemExit(0 if capture(args.executable.resolve(strict=True), args.kind, args.seconds,
                                 args.output, args.pci) else 2)
