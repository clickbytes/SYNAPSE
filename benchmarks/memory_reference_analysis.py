"""Offline arithmetic for declared memory operations, not hardware traffic."""

import math


def _positive_finite(value):
    try:
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def bandwidth(read_bytes, write_bytes, elapsed_seconds):
    """Compute declared read/write/combined decimal GB/s for one timing boundary."""
    result = {"status": "missing", "read_gb_per_second": None, "write_gb_per_second": None,
              "combined_gb_per_second": None, "units": "decimal GB/s", "error": None,
              "scope": "declared algorithmic bytes, not measured hardware traffic"}
    if read_bytes is None or write_bytes is None or elapsed_seconds is None:
        return result
    if (type(read_bytes) is not int or type(write_bytes) is not int or read_bytes < 0 or write_bytes < 0
            or read_bytes + write_bytes == 0 or not _positive_finite(elapsed_seconds)):
        result.update(status="invalid", error="byte counts must be non-negative integers with a positive total; time must be finite and positive")
        return result
    try:
        read_rate = read_bytes / elapsed_seconds / 1e9
        write_rate = write_bytes / elapsed_seconds / 1e9
        combined_rate = read_rate + write_rate
        if not all(math.isfinite(value) for value in (read_rate, write_rate, combined_rate)):
            raise OverflowError("rate is non-finite")
    except (OverflowError, ZeroDivisionError):
        result.update(status="invalid", error="rate cannot be represented as a finite number")
        return result
    result.update(status="ok", read_gb_per_second=read_rate, write_gb_per_second=write_rate,
                  combined_gb_per_second=combined_rate)
    return result


def dependent_latency(hops, elapsed_seconds):
    """Compute effective nanoseconds per completed dependent hop."""
    result = {"status": "missing", "nanoseconds_per_hop": None, "units": "ns/hop", "error": None,
              "scope": "effective dependent-hop time; memory residency is not inferred"}
    if hops is None or elapsed_seconds is None:
        return result
    if type(hops) is not int or hops <= 0 or not _positive_finite(elapsed_seconds):
        result.update(status="invalid", error="hops must be a positive integer and time finite and positive")
        return result
    try:
        value = elapsed_seconds / hops * 1e9
        if not math.isfinite(value) or value <= 0:
            raise OverflowError("latency is non-finite or underflowed")
    except (OverflowError, ZeroDivisionError):
        result.update(status="invalid", error="latency cannot be represented as a positive finite number")
        return result
    result.update(status="ok", nanoseconds_per_hop=value)
    return result
