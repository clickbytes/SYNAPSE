import csv
import pathlib
import subprocess as sp
import time
import sys

import psutil as p

path = pathlib.Path
fields = "memory.used,temperature.gpu,clocks.sm,power.draw,utilization.gpu"
while len(sys.argv) > 2 and p.pid_exists(int(sys.argv[2])):
    time.sleep(2)
with open(sys.argv[1], "x", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "utc_epoch",
            "context",
            "backend",
            "process_cpu_pct_all",
            "rss_bytes",
            *fields.split(","),
        ]
    )
    old = {}
    for i in range(3600):
        if path("../stop").exists():
            break
        start = time.time()
        for proc in p.process_iter(["name"]):
            if proc.info["name"] != "matched.exe":
                continue
            try:
                args = proc.cmdline()
                if len(args) != 6 or args[1] not in ("..\\q.gguf", "../q.gguf"):
                    continue
                cpu = proc.cpu_times()
                now = cpu.user + cpu.system
                prev = old.get(proc.pid)
                old[proc.pid] = (start, now)
                gpu = (
                    sp.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=" + fields,
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    )
                    .strip()
                    .split(", ")
                )
                w.writerow(
                    [
                        start,
                        args[3],
                        args[2],
                        100 * (now - prev[1]) / ((start - prev[0]) * p.cpu_count())
                        if prev
                        else "",
                        proc.memory_info().rss,
                        *gpu,
                    ]
                )
                f.flush()
            except (p.NoSuchProcess, p.AccessDenied):
                pass
        time.sleep(max(0.1, 1 + start - time.time()))
