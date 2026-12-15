"""Reproduce the Q-0035 warmup-cycle analysis on the retained Q-0033 archive."""

import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from benchmarks.summarize_phase_primers import finite_positive
from benchmarks.summarize_worker_epochs import PATHS

ORDERS = ("cm", "mc")
KINDS = ("common", "serial")


def transition_data(payload, path):
    rows = {}
    for line in payload.splitlines():
        row = json.loads(line)
        if row["correct"] is not True:
            raise ValueError("Invalid operator output")
        kind, _, order = row["mode"].partition("_")
        if kind in KINDS:
            key = (row["iteration"], kind, order)
            value = row["device_envelope_ms"]
            if key in rows or not finite_positive(value):
                raise ValueError(f"Invalid event record {key}")
            rows[key] = value
    expected = {(r, kind, order) for r in range(1, 22) for kind in KINDS for order in ORDERS}
    if set(rows) != expected:
        raise ValueError("Incomplete set of paired event records")

    def scored_envelope(epoch, kind, order):
        return median(rows[7 * epoch + cycle, kind, order] for cycle in range(3, 8))

    for epoch in (1, 2):
        target = path[epoch]
        direction = path[epoch - 1:epoch + 1]
        warmups = []
        for cycle in (1, 2):
            number = 7 * epoch + cycle
            ratios = {order: rows[number, "common", order] / rows[number, "serial", order] for order in ORDERS}
            match = all(v < .95 for v in ratios.values()) if target == "A" else all(v > 1.05 for v in ratios.values())
            warmups.append(dict(cycle=cycle, ratios=ratios, matches=match))
        changes = {kind: {order: scored_envelope(epoch, kind, order) / scored_envelope(epoch - 1, kind, order)
                          for order in ORDERS} for kind in KINDS}
        moves = all(v <= .95 for v in changes["common"].values()) if target == "A" else all(
            v >= 1.05 for v in changes["common"].values())
        yield dict(epoch=epoch + 1, direction=direction, warmups=warmups, after_before=changes,
                   common_moves_as_predicted=moves if direction in ("AB", "BA") else None)


def summarize(root):
    transitions = []
    with ZipFile(root / "q0033/raw-timing.zip") as archive:
        for block in range(4):
            for path in PATHS:
                data = archive.read(f"q33-{block}-{path}.out")
                transitions.extend(dict(block=block, path=path, **record) for record in transition_data(data, path))
    groups = {}
    for direction in ("AB", "BA", "AA", "BB"):
        subset = [row for row in transitions if row["direction"] == direction]
        groups[direction] = {
            "epochs": len(subset),
            "matching_first_cycle": sum(row["warmups"][0]["matches"] for row in subset),
            "matching_second_cycle": sum(row["warmups"][1]["matches"] for row in subset),
            "common_moves_as_predicted": sum(row["common_moves_as_predicted"] is True for row in subset)
            if direction in ("AB", "BA") else None,
            "median_after_before": {kind: {order: median(row["after_before"][kind][order] for row in subset)
                                           for order in ORDERS} for kind in KINDS},
        }
    return {"schema": "synapse-phase-worker-transitions/0.1",
            "first_cycle_criterion": all(groups[d]["matching_first_cycle"] >= 7 for d in ("AB", "BA")),
            "groups": groups, "epochs": transitions}


if __name__ == "__main__":
    print(json.dumps(summarize(Path("experiments/phase-control")), indent=2))
