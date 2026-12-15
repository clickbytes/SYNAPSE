"""Synthetic stack traces independent of the native scheduler."""

import struct
import unittest

from simulations.stack_check import verify


def encode(*rows):
    return b"".join(
        struct.pack("<IBcHHH", tick, owner, op.encode(), lo, hi, split)
        for tick, owner, op, lo, hi, split in rows
    )


def unit_trace(length, balanced):
    """Emit a single-context unit-latency expression by recursive splitting."""
    events = []

    def emit(lo, hi, stride):
        size = (hi - lo) // stride
        if size == 1:
            if stride == 1:
                events.append((len(events), 0, "M", lo, hi, 0))
            else:
                emit(lo, hi, 1)
            return
        left = 1 << ((size - 1).bit_length() - 1) if balanced else size - 1
        split = lo + stride * left
        emit(lo, split, stride)
        emit(split, hi, stride)
        events.append((len(events), 0, "A", lo, hi, split))

    emit(0, length, 256 if length > 256 else 1)
    events.append((len(events), 0, "S", 0, length, 0))
    return encode(*events)


class StackCheckTest(unittest.TestCase):
    def test_sequential_and_odd_carry(self):
        for length, left, tree in ((1, 1, 1), (7, 2, 3), (256, 2, 9), (768, 3, 10)):
            for mode, peak in ((False, left), (True, tree)):
                trace = unit_trace(length, mode)
                self.assertEqual(
                    verify(trace, length, mode, 1, peak, 1, 1, 1),
                    dict(cycles=2 * length, peak_words=peak),
                )
                if peak > 1:
                    with self.assertRaises(ValueError):
                        verify(trace, length, mode, 1, peak - 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            verify(unit_trace(7, False), 7, True, 1, 16, 1, 1, 1)

    def test_dual_issue_and_grant_order(self):
        # A store consumes no write port, so it can issue alongside a product.
        rows = [
            (0, 0, "M", 0, 1, 0),
            (1, 1, "M", 0, 1, 0),
            (1, 0, "S", 0, 1, 0),
            (2, 1, "S", 0, 1, 0),
        ]
        args = (1, False, 2, 2, 2, 1, 1)
        self.assertEqual(verify(encode(*rows), *args), dict(cycles=3, peak_words=1))
        with self.assertRaises(ValueError):
            verify(encode(rows[0], rows[2], rows[1], rows[3]), *args)
        with self.assertRaises(ValueError):
            verify(encode(*rows), 1, False, 2, 2, 1, 1, 1)

    def test_pending_write_and_idle_cursor(self):
        # At cycle 4 a one-cycle add would collide with context 1's
        # multiplier write at 5. Cycle 5 must resume with context 0.
        rows = [
            (0, 0, "M", 0, 1, 0),
            (1, 1, "M", 0, 1, 0),
            (2, 0, "M", 1, 2, 0),
            (3, 1, "M", 1, 2, 0),
            (5, 0, "A", 0, 2, 1),
            (6, 1, "A", 0, 2, 1),
            (7, 0, "S", 0, 2, 0),
            (8, 1, "S", 0, 2, 0),
        ]
        args = (2, False, 2, 4, 2, 2, 1)
        self.assertEqual(verify(encode(*rows), *args), dict(cycles=9, peak_words=2))
        for i, value in enumerate((4, 1, "M", 1, 1, 0)):
            altered = list(rows[4])
            altered[i] = value
            with self.assertRaises(ValueError):
                verify(encode(*rows[:4], altered, *rows[5:]), *args)
        with self.assertRaises(ValueError):
            verify(encode(*rows), 2, False, 2, 3, 2, 2, 1)

    def test_drained_store_and_invalid_payloads(self):
        rows = [
            (0, 0, "M", 0, 1, 0),
            (1, 0, "M", 1, 2, 0),
            (3, 0, "A", 0, 2, 1),
            (7, 0, "S", 0, 2, 0),
        ]
        args = (2, False, 1, 2, 2, 2, 4)
        raw = encode(*rows)
        self.assertEqual(verify(raw, *args)["cycles"], 8)
        for malformed in (
            raw[:-1],
            raw + b"x",
            raw[12:],
            raw + raw,
            encode(*rows[:-1], (8, 0, "S", 0, 2, 0)),
        ):
            with self.assertRaises(ValueError):
                verify(malformed, *args)
        with self.assertRaises(ValueError):
            verify(raw, 2, False, 1, 2, 0, 2, 4)

    def test_equal_banks_and_single_context_capacity(self):
        trace = unit_trace(7, True)
        for org in ("single", "dual"):
            self.assertEqual(
                verify(trace, 7, True, 1, 4, 1, 1, 1, organization=org)["cycles"], 14
            )
        for words in (4, 7):
            with self.assertRaises(ValueError):
                verify(trace, 7, True, 1, words, 1, 1, 1, organization="parity")
        self.assertEqual(
            verify(trace, 7, True, 1, 6, 1, 1, 1, organization="parity")["peak_words"],
            3,
        )
        with self.assertRaises(ValueError):
            verify(trace, 7, True, 1, 6, 1, 1, 1, organization="unknown")

    def test_cross_bank_pending_write(self):
        # A0 issues at 4 and completes at 5 with the preceding M1.
        trace = encode(
            (0, 0, "M", 0, 1, 0),
            (1, 1, "M", 0, 1, 0),
            (2, 0, "M", 1, 2, 0),
            (3, 1, "M", 1, 2, 0),
            (4, 0, "A", 0, 2, 1),
            (5, 1, "A", 0, 2, 1),
            (6, 0, "S", 0, 2, 0),
            (7, 1, "S", 0, 2, 0),
        )
        for org in ("dual", "parity"):
            self.assertEqual(
                verify(trace, 2, False, 2, 4, 2, 2, 1, organization=org)["cycles"], 8
            )
        with self.assertRaises(ValueError):
            verify(trace, 2, False, 2, 4, 2, 2, 1, organization="single")

    def test_same_bank_write_and_skip(self):
        # M2 and A0 could issue at 6 with identical latencies but both
        # write the even bank. At 7, M3 can issue alongside A0.
        products = [(t, t % 4, "M", t // 4, 1 + t // 4, 0) for t in range(8)]

        def trace(start):
            adds = [(start + i, i, "A", 0, 2, 1) for i in range(4)]
            stores = [(start + 4 + i, i, "S", 0, 2, 0) for i in range(4)]
            if start == 6:
                # After A0 the cursor visits A1 before M3, then wraps
                # to S0 and S1 before the last two additions.
                return encode(
                    *products[:7],
                    adds[0],
                    adds[1],
                    products[7],
                    (8, 0, "S", 0, 2, 0),
                    (9, 1, "S", 0, 2, 0),
                    (10, 2, "A", 0, 2, 1),
                    (11, 3, "A", 0, 2, 1),
                    *stores[2:],
                )
            return encode(*sorted(products + adds + stores, key=lambda row: row[0]))

        args = (2, False, 4, 8, 2, 2, 2)
        self.assertEqual(verify(trace(6), *args, organization="dual")["cycles"], 14)
        self.assertEqual(verify(trace(7), *args, organization="parity")["cycles"], 15)
        self.assertEqual(verify(trace(8), *args, organization="single")["cycles"], 16)
        for start, org in ((6, "parity"), (7, "single"), (7, "dual"), (8, "parity")):
            with self.assertRaises(ValueError):
                verify(trace(start), *args, organization=org)
