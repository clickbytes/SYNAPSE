"""Hand-timed ATTENTION schedules independent of the analytical service path."""

import unittest

from simulations.rejoin_kv_check import explicit


class AttentionReplayTest(unittest.TestCase):
    def test_newest_position_and_endpoint_charges(self):
        central = explicit(1, 8, False, 32, 1, 1)
        self.assertEqual(
            central,
            dict(
                cycles=2927,
                read_bytes=8192,
                link_bytes=8192,
                chunks=1,
                dma_busy=1036,
                compute_busy=610,
            ),
        )
        self.assertEqual(
            explicit(1, 8, True, 32, 1, 2),
            dict(central, cycles=6151, dma_busy=140, link_bytes=32768),
        )

    def test_short_final_chunk(self):
        serial = explicit(5, 32, False, 32, 1, 1)
        self.assertEqual(
            serial,
            dict(
                cycles=5635,
                read_bytes=40960,
                link_bytes=40960,
                chunks=2,
                dma_busy=1304,
                compute_busy=3050,
            ),
        )
        # The one-position DMA is hidden by the first four updates.
        self.assertEqual(explicit(5, 32, False, 32, 1, 2), dict(serial, cycles=5367))

    def test_dma_dominated_then_short_tail(self):
        # DMA completions 4108, 8216, 9252 and worker exits 6548, 10656, 11266.
        self.assertEqual(explicit(9, 8, False, 32, 1, 2)["cycles"], 12547)

    def test_two_waves_and_recurrence(self):
        # A single delivery serves both waves. Both pay for final division.
        serial = explicit(5, 64, True, 16, 4, 1)
        self.assertEqual(serial["compute_busy"], 9620)
        self.assertEqual(serial["cycles"], 13125)
        self.assertEqual(explicit(5, 64, True, 16, 4, 2)["cycles"], 12985)
        # Three full chunks force reuse of the first slot.
        result = explicit(12, 64, True, 16, 4, 2)
        self.assertEqual(result["cycles"], 2841 + 524 + 3 * 7696)
        self.assertEqual(result["chunks"], 3)
        self.assertEqual(result["dma_busy"], 1572)

    def test_reject_invalid(self):
        for index, value in (
            (0, 0),
            (0, 40961),
            (1, 0),
            (2, 1),
            (3, 0),
            (4, 0),
            (5, 0),
            (5, 3),
        ):
            args = [1, 32, False, 32, 1, 1]
            args[index] = value
            with self.subTest(args=args), self.assertRaises(ValueError):
                explicit(*args)
