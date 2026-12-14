import struct
import unittest

from benchmarks.windows_cache_topology import parse_records


def cache_record(group_count=1):
    header = struct.pack("<II", 2, 56)
    body = struct.pack("<BBHII18xH", 3, 12, 64, 20 * 1024 * 1024, 0, group_count)
    affinity = struct.pack("<QH6x", 0xFFFF, 0)
    return header + body + affinity


class TestWindowsCacheTopology(unittest.TestCase):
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
