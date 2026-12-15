import struct
import unittest

from benchmarks.windows_cache_topology import describe_logical_cpu, parse_records


def cache_record(group_count=1):
    header = struct.pack("<II", 2, 56)
    body = struct.pack("<BBHII18xH", 3, 12, 64, 20 * 1024 * 1024, 0, group_count)
    affinity = struct.pack("<QH6x", 0xFFFF, 0)
    return header + body + affinity


class TestWindowsCacheTopology(unittest.TestCase):
    def test_describes_sparse_multigroup_snapshot(self):
        def core(group, mask, efficiency):
            return {"relationship": "processor_core", "flags": 0, "efficiency_class": efficiency,
                    "groups": [{"group": group, "mask_hex": mask}]}
        cache = {"relationship": "cache", "level": 2, "cache_size_bytes": 1024,
                 "groups": [{"group": 0, "mask_hex": "0x8"}, {"group": 1, "mask_hex": "0x20"}]}
        doc = {"schema": "synapse-windows-topology/draft", "processor_cores": [core(0, "0x8", 1), core(1, "0x20", 0)], "caches": [cache]}
        result = describe_logical_cpu(doc, 1, 5)
        self.assertEqual(result["core"]["efficiency_class"], 0)
        self.assertEqual(result["caches"], [cache])
        with self.assertRaises(ValueError):
            describe_logical_cpu(doc, 1, 3)
        doc["processor_cores"].append(core(1, "0x20", 1))
        with self.assertRaises(ValueError):
            describe_logical_cpu(doc, 1, 5)

    def test_describes_legacy_parsed_cache_and_rejects_bad_inputs(self):
        core = {"relationship": "processor_core", "flags": 0, "efficiency_class": 1,
                "groups": [{"group": 0, "mask_hex": "0x1"}]}
        doc = {"schema": "synapse-windows-topology/draft", "processor_cores": [core], "caches": parse_records(cache_record(0), 2)}
        self.assertEqual(len(describe_logical_cpu(doc, 0, 0)["caches"]), 1)
        for group, cpu in ((True, 0), (0, 64), (-1, 0)):
            with self.subTest(group=group, cpu=cpu), self.assertRaises(ValueError):
                describe_logical_cpu(doc, group, cpu)

    def test_decodes_current_and_legacy_cache_masks(self):
        decoded = parse_records(cache_record(), 2)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(len(parse_records(cache_record(0), 2)), 1)

    def test_rejects_truncation_and_missing_group(self):
        for data in (cache_record()[:-1], cache_record(2), b"\x00" * 8):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_records(data, 2)

    def test_rejects_zero_and_duplicate_group_masks(self):
        original = cache_record()
        zero = original[:-16] + struct.pack("<QH6x", 0, 0)
        duplicate = struct.pack("<II", 2, 72) + cache_record(2)[8:] + original[-16:]
        for data in (zero, duplicate):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "group mask"):
                parse_records(data, 2)
