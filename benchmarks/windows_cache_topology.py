#!/usr/bin/env python3
"""Read Windows x64 OS-reported cache and processor-core topology."""

import ctypes
import json
import os
import platform
import struct
import sys


RELATION_PROCESSOR_CORE = 0
RELATION_CACHE = 2
MAX_BUFFER = 16 * 1024 * 1024


def parse_records(data, expected_relationship):
    """Parse bounded x64 SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX records."""
    if expected_relationship not in (RELATION_PROCESSOR_CORE, RELATION_CACHE):
        raise ValueError("unsupported relationship")
    if not isinstance(data, bytes):
        raise ValueError("data must be bytes")
    records = []
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("truncated record header")
        relation, size = struct.unpack_from("<II", data, offset)
        if relation != expected_relationship or size < 8 or size > len(data) - offset:
            raise ValueError("invalid relationship or record size")
        body = data[offset + 8:offset + size]
        if relation == RELATION_PROCESSOR_CORE:
            if len(body) < 24:
                raise ValueError("truncated processor record")
            flags, efficiency = struct.unpack_from("<BB", body, 0)
            count = struct.unpack_from("<H", body, 22)[0]
            if count != 1:
                raise ValueError("processor core must have one group mask")
            mask_offset = 24
            record = {"relationship": "processor_core", "flags": flags, "efficiency_class": efficiency}
        else:
            if len(body) < 32:
                raise ValueError("truncated cache record")
            level, associativity, line_size, cache_size, cache_type = struct.unpack_from("<BBHII", body, 0)
            count = struct.unpack_from("<H", body, 30)[0]
            # Older Windows leaves this field reserved and uses the single GroupMask union member.
            count = count or 1
            mask_offset = 32
            record = {"relationship": "cache", "level": level, "associativity": associativity,
                      "line_size_bytes": line_size, "cache_size_bytes": cache_size, "cache_type": cache_type}
        if count > (len(body) - mask_offset) // 16:
            raise ValueError("truncated group masks")
        record["groups"] = []
        groups_seen = set()
        for index in range(count):
            mask, group = struct.unpack_from("<QH", body, mask_offset + index * 16)
            if mask == 0 or group in groups_seen:
                raise ValueError("invalid or duplicate affinity group mask")
            groups_seen.add(group)
            record["groups"].append({"group": group, "mask_hex": "0x%016x" % mask})
        records.append(record)
        offset += size
    return records


def query_relationship(relationship):
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("requires 64-bit Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    function = kernel.GetLogicalProcessorInformationEx
    function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    function.restype = ctypes.c_int
    size = ctypes.c_uint32(0)
    if function(relationship, None, ctypes.byref(size)) or ctypes.get_last_error() != 122:
        raise OSError(ctypes.get_last_error(), "topology buffer sizing failed")
    for _ in range(3):
        if size.value == 0 or size.value > MAX_BUFFER:
            raise ValueError("invalid topology buffer size")
        buffer = ctypes.create_string_buffer(size.value)
        capacity = size.value
        if function(relationship, buffer, ctypes.byref(size)):
            if size.value > capacity:
                raise ValueError("returned topology exceeds buffer")
            return bytes(buffer.raw[:size.value])
        if ctypes.get_last_error() != 122:
            raise OSError(ctypes.get_last_error(), "topology query failed")
    raise RuntimeError("topology changed repeatedly while querying")


def main():
    try:
        result = {"schema": "synapse-windows-topology/draft", "platform": platform.platform(),
                  "scope": "OS-reported topology; not measured thread placement",
                  "processor_cores": parse_records(query_relationship(RELATION_PROCESSOR_CORE), RELATION_PROCESSOR_CORE),
                  "caches": parse_records(query_relationship(RELATION_CACHE), RELATION_CACHE)}
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "unavailable", "error": str(exc)}))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
