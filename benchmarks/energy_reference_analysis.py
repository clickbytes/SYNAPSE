"""Offline arithmetic for instantaneous power and cumulative energy readings."""

import math


def difference_cumulative_energy_mj(before, after, *, same_counter_epoch):
    """Subtract two unsigned 64-bit counter readings when comparability is declared.

    The caller must establish the same device, electrical boundary and counter
    epoch. This helper cannot detect a hidden reset or verify workload alignment.
    """
    result = {"status": "invalid", "counter_delta_millijoules": None, "reason": None}
    if same_counter_epoch is not None and type(same_counter_epoch) is not bool:
        result["reason"] = "counter epoch check must be boolean or null"
    elif any(value is not None and (type(value) is not int or not 0 <= value < 2**64)
             for value in (before, after)):
        result["reason"] = "counter readings must be unsigned 64-bit integers or null"
    elif same_counter_epoch is False:
        result["reason"] = "counter readings do not share the required identity and epoch"
    elif before is None or after is None or same_counter_epoch is None:
        result.update(status="incomplete", reason="missing counter reading or epoch evidence")
    elif after < before:
        result["reason"] = "counter decreased"
    else:
        result.update(status="complete", counter_delta_millijoules=after - before)
    return result


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def integrate_instantaneous_power(start, end, samples, max_gap_seconds):
    """Integrate bracketed valid segments; incomplete coverage has no total energy.

    Times are seconds on one mapped monotonic clock, powers are watts or None.
    Linear interpolation is an assumption, not a bound on unsampled power.
    """
    result = {"status": "invalid", "energy_joules": None, "covered_seconds": 0.0,
              "interval_seconds": None, "error": None,
              "scope": "declared boundary; instantaneous samples with linear interpolation",
              "uncertainty": "unquantified"}
    if (not _finite_number(start) or not _finite_number(end) or end <= start
            or not _finite_number(max_gap_seconds) or max_gap_seconds <= 0):
        result["error"] = "interval and maximum gap must be finite and valid"
        return result
    duration = end - start
    if not _finite_number(duration) or duration <= 0:
        result["error"] = "interval duration cannot be represented"
        return result
    result["interval_seconds"] = duration
    if not isinstance(samples, (list, tuple)):
        result["error"] = "samples must be an ordered sequence"
        return result
    previous_time = None
    for row in samples:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            result["error"] = "each sample must contain time and power"
            return result
        timestamp, power = row
        if (not _finite_number(timestamp)
                or (power is not None and (not _finite_number(power) or power < 0))
                or (previous_time is not None and timestamp <= previous_time)):
            result["error"] = "sample times must increase and power must be finite and nonnegative or null"
            return result
        previous_time = timestamp
    covered, energy = 0.0, 0.0
    last_end, gap = start, False
    following = iter(samples)
    next(following, None)
    for (t0, p0), (t1, p1) in zip(samples, following):
        if p0 is None or p1 is None or t1 - t0 > max_gap_seconds:
            continue
        left, right = max(start, t0), min(end, t1)
        if right <= left:
            continue
        try:
            span = t1 - t0
            left_fraction = (left - t0) / span
            right_fraction = (right - t0) / span
            left_power = p0 if left == t0 else p0 * (1 - left_fraction) + p1 * left_fraction
            right_power = p1 if right == t1 else p0 * (1 - right_fraction) + p1 * right_fraction
            segment = (left_power / 2 + right_power / 2) * (right - left)
            if left != last_end:
                gap = True
            last_end = right
            covered += right - left
            energy += segment
            if not all(_finite_number(v) and v >= 0 for v in (left_power, right_power, segment, covered, energy)):
                raise OverflowError
        except (OverflowError, ZeroDivisionError):
            result["error"] = "integration arithmetic cannot be represented"
            return result
    result["covered_seconds"] = covered
    # Exact endpoints and adjacency avoid promoting rounded coverage to complete.
    complete = not gap and last_end == end
    result["status"] = "complete" if complete else "incomplete"
    if complete:
        result["energy_joules"] = energy
    return result
