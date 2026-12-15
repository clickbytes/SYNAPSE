"""Analyze the frozen NVML load steps without integrating averaged power."""

import argparse
import json
from pathlib import Path
from statistics import median


def energy_sample(item):
    reading = item["energy_mj"]
    if reading["status"] != 0 or type(reading["value"]) is not int:
        raise ValueError("cumulative reading missing")
    if reading["end_ns"] < reading["start_ns"]:
        raise ValueError("inverted query bracket")
    return reading


def interval(samples):
    readings = [energy_sample(item) for item in samples]
    if len(readings) < 2:
        raise ValueError("insufficient energy endpoints")
    midpoints = [(r["start_ns"] + r["end_ns"]) / 2 for r in readings]
    elapsed = (midpoints[-1] - midpoints[0]) / 1e9
    if elapsed < 2:
        raise ValueError("interval shorter than two seconds")
    delta = readings[-1]["value"] - readings[0]["value"]
    powers = [item["power_mw"]["value"] / 1000 for item in samples if item["power_mw"]["status"] == 0]
    return {
        "elapsed_s": elapsed,
        "change_mj": delta,
        "counter_rate_w": delta / 1000 / elapsed,
        "power_field_median_w": median(powers) if powers else None,
        "energy_polls": len(readings),
        "unchanged_adjacent_reads": sum(a["value"] == b["value"] for a, b in zip(readings, readings[1:])),
        "max_energy_query_bracket_ms": max((r["end_ns"] - r["start_ns"]) / 1e6 for r in readings),
    }


def analyze(path, kind, seconds):
    inv = json.loads(path.read_text(encoding="utf-8-sig"))
    events = {item["data"]["event"]: item for item in inv["events"]}
    if (inv["status"] != "captured" or inv["returncode"] != 0 or not inv["driver"]
            or inv["driver"] != inv["driver_after"] or events["result"]["data"]["correct"] is not True
            or events["ready"]["data"]["kind"] != kind or events["ready"]["data"]["seconds"] != seconds
            or inv["pci"] != "00000000:01:00.0"):
        raise ValueError("worker, device or continuity checks failed")
    readings = [energy_sample(sample) for sample in inv["samples"]]
    if any(b["value"] < a["value"] for a, b in zip(readings, readings[1:])):
        raise ValueError("counter decreased during capture")
    before = next(item for item in inv["samples"] if item["phase"] == "before_release")
    after = next(item for item in inv["samples"] if item["phase"] == "after_completion_before_validation")
    started, stopped = events["started"]["received_ns"], events["stopped"]["received_ns"]
    worker = events["stopped"]["data"]
    if not seconds * 1e9 <= worker["host_elapsed_ns"] <= (seconds + 0.25) * 1e9:
        raise ValueError("measured worker elapsed time outside request bounds")
    preceding = [item for item in inv["samples"] if item["phase"] == "preceding_no_worker_load"]
    baseline_cut = energy_sample(preceding[0])["start_ns"] + 2_000_000_000
    base = interval([item for item in preceding if energy_sample(item)["start_ns"] >= baseline_cut])
    active = interval([
        item for item in inv["samples"] if item["phase"] == "during_worker_window"
        and energy_sample(item)["start_ns"] >= started + 1_000_000_000
        and energy_sample(item)["end_ns"] <= stopped - 1_000_000_000
    ])
    return {
        "status": "eligible_under_continuity_assumption",
        "worker_ops": worker["ops"],
        "worker_elapsed_s": worker["host_elapsed_ns"] / 1e9,
        "preceding": base,
        "active": active,
        "active_minus_preceding_w": active["counter_rate_w"] - base["counter_rate_w"],
        "outer_counter_delta_mj": energy_sample(after)["value"] - energy_sample(before)["value"],
        "outer_poll_elapsed_s": (energy_sample(after)["end_ns"] - energy_sample(before)["start_ns"]) / 1e9,
    }


def summarize(root):
    cells = {}
    for kind in ("compute", "copy"):
        for seconds in (6, 15):
            rows = []
            for sweep in range(3):
                path = root / f"q27-{sweep}-{kind}-{seconds}.json"
                try:
                    rows.append(analyze(path, kind, seconds))
                except (ValueError, StopIteration, KeyError, TypeError, IndexError, OSError) as exc:
                    rows.append({"status": "missing_or_ineligible", "reason": str(exc)})
            eligible = [r for r in rows if r["status"] == "eligible_under_continuity_assumption"]
            cells[f"{kind}-{seconds}"] = {
                "eligible": len(eligible), "above_10_w": sum(r["active_minus_preceding_w"] > 10 for r in eligible),
                "median_active_w": median(r["active"]["counter_rate_w"] for r in eligible) if eligible else None,
                "processes": rows,
            }
    duration_ratios = {}
    for kind in ("compute", "copy"):
        short, long = (cells[f"{kind}-{s}"]["median_active_w"] for s in (6, 15))
        duration_ratios[kind] = short / long if short is not None and long else None
    return {"scope": "GPU counter-rate observations at host poll boundaries; no worker attribution",
            "cells": cells, "short_long_rate_ratios": duration_ratios}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
