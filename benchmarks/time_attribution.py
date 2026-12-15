"""Offline coverage arithmetic for declared intervals on one clock."""


def summarize_phase_intervals(phase_start_ns, phase_end_ns, support, intervals):
    """Summarize half-open integer-nanosecond intervals without causal inference.

    Support declares where observation is valid. Intervals outside it are unknown,
    even when a stage interval spans the gap. All input spans must have positive
    duration; spans outside the phase are accepted and clipped away.
    """
    result = {
        "status": "invalid", "error": None, "phase_ns": None,
        "supported_ns": None, "unknown_ns": None, "unattributed_ns": None,
        "overlap_ns": None, "categories": {},
        "scope": "declared interval coverage on one clock; no causal inference",
    }
    if (type(phase_start_ns) is not int or type(phase_end_ns) is not int
            or phase_start_ns >= phase_end_ns):
        result["error"] = "phase must have strictly increasing integer endpoints"
        return result
    if not isinstance(support, (list, tuple)) or not isinstance(intervals, (list, tuple)):
        result["error"] = "support and intervals must be sequences"
        return result

    events = {}
    categories = set()

    def add_event(time, category, delta):
        events.setdefault(time, []).append((category, delta))

    for rows, length in ((support, 2), (intervals, 3)):
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != length:
                result["error"] = "invalid interval row"
                return result
            start, end = row[:2]
            if type(start) is not int or type(end) is not int or start >= end:
                result["error"] = "interval endpoints must be increasing integers"
                return result
            category = None
            if length == 3:
                category = row[2]
                if not isinstance(category, str) or not category.strip():
                    result["error"] = "category must be a nonempty string"
                    return result
                categories.add(category)
            left, right = max(start, phase_start_ns), min(end, phase_end_ns)
            if left < right:
                add_event(left, category, 1)
                add_event(right, category, -1)

    totals = {name: {"covered_ns": 0, "exclusive_ns": 0}
              for name in sorted(categories)}
    active = {}
    support_count = 0
    supported = unattributed = overlap = 0
    previous = phase_start_ns
    for time in sorted(events):
        duration = time - previous
        if support_count:
            supported += duration
            count = len(active)
            if not count:
                unattributed += duration
            elif count == 1:
                name = next(iter(active))
                totals[name]["exclusive_ns"] += duration
            else:
                overlap += duration
        for category, delta in events[time]:
            if category is None:
                support_count += delta
            else:
                # The cumulative supported clock advances only during observed spans.
                count, started_at = active.get(category, (0, supported))
                count += delta
                if count:
                    active[category] = (count, started_at)
                else:
                    totals[category]["covered_ns"] += supported - started_at
                    del active[category]
        previous = time

    phase = phase_end_ns - phase_start_ns
    result.update(status="ok", phase_ns=phase, supported_ns=supported,
                  unknown_ns=phase - supported, unattributed_ns=unattributed,
                  overlap_ns=overlap, categories=totals)
    return result
