"""Synthetic admission faults and a tiny exhaustive oracle comparison."""

from copy import deepcopy
from itertools import product
import unittest

from simulations.sharing_admission import simulate
from simulations.sharing_check import check, check_witness
from simulations.sharing_oracle import optimal


def fixture(ages):
    return 3920 + 56 * (len(ages) - 1) + 10 * sum(ages)


def enumerate_costs(duration, solo, lanes):
    """Unmemoized mask enumeration with explicit per-request timelines."""
    limit = len(solo)

    def extend(timelines, now):
        if all(len(x) == limit for x in timelines):
            yield now
            return
        for mask in range(1, 1 << lanes):
            chosen = [i for i in range(lanes) if mask & (1 << i)]
            if any(len(timelines[i]) == limit for i in chosen):
                continue
            if len(timelines[0]) < limit and 0 not in chosen:
                continue
            end = now + duration(tuple(len(timelines[i]) for i in chosen))
            if 0 in chosen:
                interval = end - (timelines[0][-1] if timelines[0] else 0)
                if interval > 21 * solo[len(timelines[0])] // 20:
                    continue
            after = [
                ts + [end] if i in chosen else ts for i, ts in enumerate(timelines)
            ]
            yield from extend(after, end)

    yield from extend([[] for _ in range(lanes)], 0)


class SharingCheckTest(unittest.TestCase):
    def test_synthetic_schedules(self):
        for policy, pattern, scale in product(
            ("serial", "greedy", "guard"),
            ("together", "stagger", "late", "later"),
            (1, 2, 8),
        ):
            with self.subTest(policy=policy, pattern=pattern, scale=scale):
                schedule = simulate(fixture, policy, pattern, scale)
                check(schedule, policy, pattern, scale, fixture)

    def test_guard_boundary_and_skipped_prefix(self):
        # Two lanes take exactly 105% of the isolated 4000 cycles.
        schedule = simulate(fixture, "guard", "together")
        first = schedule["passes"][0]
        self.assertEqual(
            (first["end"], first["lanes"], first["checks"]), (4200, [0, 1], 4)
        )
        check(schedule, "guard", "together", 2, fixture)

        # A rejected smaller prefix cannot terminate a scan early.
        def irregular(ages):
            return {1: 3920, 2: 4400, 3: 3920, 4: 4700}[len(ages)]

        schedule = simulate(irregular, "guard", "together")
        self.assertEqual(schedule["passes"][0]["lanes"], [0, 1, 2])
        check(schedule, "guard", "together", 2, irregular)
        with self.assertRaises(ValueError):
            check(schedule, "guard", "together", 2, fixture)

    def test_late_arrival_and_guard_exception(self):
        def tiny(_):
            return 3

        schedule = simulate(tiny, "guard", "late")
        self.assertEqual(schedule["arrivals"][0], 20)
        first, second = schedule["passes"][:2]
        self.assertEqual(first["lanes"], [1, 2, 3])
        self.assertLess(20, first["control"])
        self.assertTrue(second["exception"])
        self.assertEqual(second["lanes"], [0])
        check(schedule, "guard", "late", 2, tiny)
        first["lanes"] = [0, 1, 2, 3]
        with self.assertRaises(ValueError):
            check(schedule, "guard", "late", 2, tiny)

    def test_corrupted_receipts(self):
        schedule = simulate(fixture, "guard", "together")
        first = schedule["passes"][0]
        for key, bad in dict(
            start=1,
            end=first["end"] - 1,
            ready=3,
            checks=2,
            control=first["control"] - 32,
            lanes=[0, 0],
            positions=[0, 1],
            exception=True,
        ).items():
            trial = deepcopy(schedule)
            trial["passes"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(trial, "guard", "together", 2, fixture)
        for key in (
            "arrivals",
            "response",
            "intervals",
            "completion",
            "passes",
            "makespan",
        ):
            trial = deepcopy(schedule)
            trial[key] = trial[key][:-1] if key != "makespan" else trial[key] + 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(trial, "guard", "together", 2, fixture)
        for bad in ([1, 0], [0, 2], [0], [0, 1, 2], [False, 1]):
            trial = deepcopy(schedule)
            trial["passes"][0]["lanes"] = bad
            with self.assertRaises(ValueError):
                check(trial, "guard", "together", 2, fixture)

    def test_oracle_and_bad_witnesses(self):
        def duration(ages):
            return 2000 + 100 * (len(ages) - 1) + 50 * sum(ages)

        solo = [duration((age,)) for age in range(2)]
        costs = list(enumerate_costs(duration, solo, 3))
        self.assertGreater(len(set(costs)), 1)
        result = optimal(duration, solo, limit=2, lanes=3)
        self.assertEqual(result["cycles"], min(costs))
        check_witness(result, duration, solo, limit=2, lanes=3)
        for batch in ([1], [0, 1, 2], [0, 0], [-1], [], [3]):
            bad = deepcopy(result)
            bad["passes"][0]["lanes"] = batch
            with self.assertRaises(ValueError):
                check_witness(bad, duration, solo, limit=2, lanes=3)
        result["cycles"] += 1
        with self.assertRaises(ValueError):
            check_witness(result, duration, solo, limit=2, lanes=3)
