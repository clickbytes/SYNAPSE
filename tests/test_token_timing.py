import unittest

from benchmarks.token_timing import summarize_token_timing


class TestTokenTiming(unittest.TestCase):
    def test_single_token_events_supply_host_observed_intervals(self):
        result = summarize_token_timing(10, [(42, 1), (48, 1), (48, 1)], complete=True)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["first_token_ns"], 32)
        self.assertEqual(result["chunk_gaps_ns"], [6, 0])
        self.assertEqual(result["individual_token_intervals_ns"], [6, 0])
        self.assertEqual(result["observed_tokens"], 3)

    def test_coalesced_chunks_do_not_supply_individual_token_intervals(self):
        result = summarize_token_timing(0, [(3, 2), (9, 1), (12, 4)], complete=True)
        self.assertEqual(result["first_token_ns"], 3)
        self.assertEqual(result["chunk_gaps_ns"], [6, 3])
        self.assertEqual(result["observed_chunks"], 3)
        self.assertEqual(result["observed_tokens"], 7)
        self.assertIsNone(result["individual_token_intervals_ns"])

    def test_partial_and_empty_requests_preserve_scope(self):
        result = summarize_token_timing(-4, [(-3, 1)], complete=False)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["first_token_ns"], 1)
        self.assertEqual(result["individual_token_intervals_ns"], [])
        self.assertIsNone(summarize_token_timing(0, [], complete=True)["first_token_ns"])

    def test_rejects_malformed_timestamps_and_counts(self):
        for observed in ([(0, 0)], [(-1, 1)], [(1, 1), (0, 1)], [(True, 1)], [(1, False)], [(1.0, 1)], [(1,)]):
            with self.subTest(observed=observed), self.assertRaises(ValueError):
                summarize_token_timing(0, observed, complete=True)
        with self.assertRaises(ValueError):
            summarize_token_timing(0, [], complete=1)
