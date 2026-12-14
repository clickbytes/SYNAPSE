#!/usr/bin/env python3
"""Describe paired process medians without pooling repetitions or certifying evidence."""

import math


def _positive_finite(value):
    try:
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def summarize_repeatability(plan, process_medians, *, minimum_complete_blocks):
    """Summarize planned pairs using caller-supplied per-invocation process medians."""
    if not isinstance(minimum_complete_blocks, int) or isinstance(minimum_complete_blocks, bool) or minimum_complete_blocks < 1:
        raise ValueError("minimum_complete_blocks must be a positive integer")
    if (not isinstance(plan, dict) or plan.get("schema") != "synapse-repeatability-plan/draft"
            or not isinstance(plan.get("blocks"), list) or not plan["blocks"]):
        raise ValueError("supported non-empty repeatability plan required")
    if not isinstance(process_medians, dict):
        raise ValueError("process_medians must map invocation IDs to process medians")

    block_ids, pair_ids, invocation_ids = set(), set(), set()
    pairs = []
    cells_by_block = {}
    for block in plan["blocks"]:
        if not isinstance(block, dict) or not isinstance(block.get("block_id"), str) or not block["block_id"]:
            raise ValueError("invalid block ID")
        block_id = block["block_id"]
        if block_id in block_ids or not isinstance(block.get("pairs"), list) or not block["pairs"]:
            raise ValueError("duplicate block or missing pairs")
        block_ids.add(block_id)
        cells_by_block[block_id] = set()
        for pair in block["pairs"]:
            if not isinstance(pair, dict) or not isinstance(pair.get("pair_id"), str) or not pair["pair_id"]:
                raise ValueError("invalid pair ID")
            pair_id, cell = pair["pair_id"], pair.get("cell")
            if pair_id in pair_ids or not isinstance(cell, str) or not cell or cell in cells_by_block[block_id]:
                raise ValueError("duplicate pair or invalid cell")
            pair_ids.add(pair_id)
            cells_by_block[block_id].add(cell)
            invocations = pair.get("invocations")
            if not isinstance(invocations, list) or len(invocations) != 2:
                raise ValueError("each pair needs two invocations")
            by_backend = {}
            for invocation in invocations:
                if not isinstance(invocation, dict):
                    raise ValueError("invalid invocation")
                invocation_id, backend = invocation.get("invocation_id"), invocation.get("backend")
                if (not isinstance(invocation_id, str) or not invocation_id or invocation_id in invocation_ids
                        or backend not in ("cpu", "cuda") or backend in by_backend):
                    raise ValueError("invalid or duplicate invocation")
                invocation_ids.add(invocation_id)
                by_backend[backend] = invocation_id
            pairs.append((block_id, pair_id, cell, by_backend))
    if any(cells != next(iter(cells_by_block.values())) for cells in cells_by_block.values()):
        raise ValueError("each block must cover the same cells")
    if any(key not in invocation_ids for key in process_medians):
        raise ValueError("unknown invocation ID")
    if any(not _positive_finite(value) for value in process_medians.values()):
        raise ValueError("process medians must be positive finite numbers")

    pair_reports = []
    ratios = {cell: [] for cell in next(iter(cells_by_block.values()))}
    for block_id, pair_id, cell, ids in pairs:
        missing = [ids[backend] for backend in ("cpu", "cuda") if ids[backend] not in process_medians]
        report = {"block_id": block_id, "pair_id": pair_id, "cell": cell,
                  "invocations": ids, "status": "incomplete" if missing else "complete",
                  "missing_invocations": missing, "cuda_cpu_ratio": None}
        if not missing:
            ratio = process_medians[ids["cuda"]] / process_medians[ids["cpu"]]
            if not _positive_finite(ratio):
                raise ValueError("paired ratio must be positive and finite")
            report["cuda_cpu_ratio"] = ratio
            ratios[cell].append(ratio)
        pair_reports.append(report)
    cell_reports = []
    for cell in sorted(ratios):
        values = sorted(ratios[cell])
        midpoint = len(values) // 2
        median = None
        if values:
            median = values[midpoint]
            if len(values) % 2 == 0:
                lower = values[midpoint - 1]
                median = lower + (median - lower) / 2
        cell_reports.append({"cell": cell, "complete_pairs": len(values), "planned_pairs": len(block_ids),
                             "status": "sufficient" if len(values) >= minimum_complete_blocks else "incomplete",
                             "median_cuda_cpu_ratio": median,
                             "min_cuda_cpu_ratio": min(values) if values else None,
                             "max_cuda_cpu_ratio": max(values) if values else None})
    return {"schema": "synapse-repeatability-summary/draft", "scientific_acceptance": "unverified",
            "minimum_complete_blocks": minimum_complete_blocks, "pairs": pair_reports, "cells": cell_reports,
            "limitations": ["Ratios summarize caller-supplied process medians; provenance and quality remain unverified.",
                            "No repetitions are pooled and no statistical significance is inferred."]}
