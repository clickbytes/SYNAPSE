"""Small transfer fixtures, independent of the analytic projection model."""

import unittest

from simulations.beat_replay import replay


class BeatReplayTest(unittest.TestCase):
    def test_bus_grants_preserve_wire_state(self):
        # Two groups, including the last single sink. The second group
        # starts at 00 after the previous group left FF on the bus.
        self.assertEqual(
            replay("bus", 4, 1, 3, True, [b"\x00\xff"]),
            dict(cycles=8, byte_hops=4, toggles=24, peak_buffer=0),
        )
        self.assertEqual(
            replay("bus", 4, 2, 4, False, [b"\xff\xff"] * 4),
            dict(cycles=12, byte_hops=8, toggles=16, peak_buffer=0),
        )

    def test_tree_multicast_pipeline(self):
        # With short streams the third forwarder starts filling only as
        # the two first-level queues drain. Individual peaks need not coincide.
        for n, depth, peaks in [(4, 2, (1, 2, 3, 3, 3)), (8, 3, (2, 4, 6, 7, 9))]:
            for beats, peak in zip((1, 2, 3, 4, 17), peaks, strict=True):
                payload = b"\xff\x00" * beats
                result = replay("tree", n, 2, 1, True, [payload])
                self.assertEqual(result["cycles"], beats + 3 * depth - 1)
                self.assertEqual(result["byte_hops"], n * len(payload))
                self.assertEqual(result["toggles"], n * 8)
                self.assertEqual(result["peak_buffer"], peak * 2)

    def test_gather_credit_and_priority(self):
        # On link 1 the values 1, 4, 8 cause 1 + 2 + 2 flips.
        # Three other single-beat links flip one bit each.
        self.assertEqual(
            replay("tree", 4, 1, 1, False, [bytes([1 << i]) for i in range(4)]),
            dict(cycles=5, byte_hops=6, toggles=8, peak_buffer=2),
        )
        for n, largest, total_depth in [(4, 3, 6), (8, 5, 16)]:
            for beats in (1, 2, 3, 4, 13, 64):
                packets = [bytes((i, beats)) * beats for i in range(n)]
                result = replay("tree", n, 2, n, False, packets)
                self.assertEqual(result["cycles"], 2 + largest * beats)
                self.assertEqual(result["byte_hops"], total_depth * beats * 2)
                self.assertEqual(result["peak_buffer"], (n - 2) * min(3, beats) * 2)

    def test_varied_data_repeatable(self):
        packets = [bytes((i + j) % 256 for j in range(256)) for i in range(8)]
        for top in ("bus", "tree"):
            result = replay(top, 8, 4, 2, False, packets)
            self.assertEqual(result, replay(top, 8, 4, 2, False, packets))
            self.assertGreater(result["toggles"], 0)
            self.assertLessEqual(result["toggles"], result["byte_hops"] * 8)

    def test_reject_invalid(self):
        for args in [
            ("ring", 4, 1, 4, True, [b"a"]),
            ("bus", 4, 0, 4, True, [b"a"]),
            ("bus", 4, 1, 5, True, [b"a"]),
            ("bus", 4, 1, 1, True, [b""]),
            ("tree", 4, 2, 1, True, [b"a"]),
            ("tree", 4, 1, 1, False, [b"a"]),
            ("tree", 4, 1, 1, False, [b"a"] * 3 + [b"bc"]),
        ]:
            with self.assertRaises(ValueError):
                replay(*args)
