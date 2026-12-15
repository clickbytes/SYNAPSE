import unittest

from benchmarks.time_attribution import summarize_phase_intervals


class TestTimeAttribution(unittest.TestCase):
    def test_same_category_union_with_intercategory_overlap(self):
        result = summarize_phase_intervals(0, 10, [(0, 10)], [(1, 6, "A"), (3, 5, "A"), (4, 8, "B")])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["categories"], {
            "A": {"covered_ns": 5, "exclusive_ns": 3},
            "B": {"covered_ns": 4, "exclusive_ns": 2},
        })
        self.assertEqual((result["overlap_ns"], result["unattributed_ns"], result["unknown_ns"]), (2, 3, 0))

    def test_missing_support_cannot_be_filled_by_long_events(self):
        result = summarize_phase_intervals(0, 10, [(0, 4), (6, 10)], [(1, 9, "A")])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["supported_ns"], 8)
        self.assertEqual(result["unknown_ns"], 2)
        self.assertEqual(result["unattributed_ns"], 2)
        self.assertEqual(result["categories"]["A"], {"covered_ns": 6, "exclusive_ns": 6})

    def test_clips_span_and_counts_touching_endpoints_once(self):
        result = summarize_phase_intervals(1, 7, [(0, 5), (3, 9)], [(0, 4, "A"), (4, 9, "B")])
        self.assertEqual(result["phase_ns"], 6)
        self.assertEqual(result["supported_ns"], 6)
        self.assertEqual(result["overlap_ns"], 0)
        self.assertEqual(result["unattributed_ns"], 0)
        self.assertEqual(result["categories"]["A"]["exclusive_ns"], 3)
        self.assertEqual(result["categories"]["B"]["exclusive_ns"], 3)

    def test_empty_support_gives_unknown_phase_time(self):
        result = summarize_phase_intervals(-10, 0, [], [(-10, 0, "A")])
        self.assertEqual(result["supported_ns"], 0)
        self.assertEqual(result["unknown_ns"], 10)
        self.assertEqual(result["unattributed_ns"], 0)

    def test_rejects_malformed_timestamps_and_labels(self):
        for intervals in ([(0, 1, " ")], [(1, 0, "A")], [(False, 1, "A")], [(0, 1.0, "A")], [(0, 0, "A")]):
            with self.subTest(intervals=intervals):
                result = summarize_phase_intervals(0, 10, [(0, 10)], intervals)
                self.assertEqual(result["status"], "invalid")
                self.assertIsNone(result["unknown_ns"])
