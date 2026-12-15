"""Exercise the common-input gate without reading model weights."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from simulations import layer_diagnostic as diagnostic


class DiagnosticTest(unittest.TestCase):
    def test_only_final_layer_recomputed_in_fp64(self):
        start = np.arange(16, dtype=np.float32).reshape(4, 4)
        visited = []

        def oracle(_, x, index):
            self.assertEqual(index, len(visited))
            visited.append(index)
            np.testing.assert_array_equal(x, start + index)
            return dict(residual=x.copy(), output=x + 1)

        def candidate(x, weights, mode):
            self.assertEqual(x.dtype, np.float64)
            np.testing.assert_array_equal(x, start + 35)
            out = x + 1
            out[0, 0] += 1
            if mode == "columns":
                x[2, 1] += 1
            return dict(residual=x, output=out)

        with (
            patch.object(diagnostic, "reference", side_effect=oracle),
            patch.object(diagnostic, "_decode", return_value=({}, {})) as decode,
            patch.object(diagnostic, "layer", side_effect=candidate) as layer,
        ):
            result = diagnostic.diagnose({}, start)
        self.assertEqual(visited, list(range(36)))
        decode.assert_called_once_with({}, 35)
        self.assertEqual(
            [call.args[2] for call in layer.call_args_list], ["rows", "columns"]
        )
        self.assertEqual(result["rows_vs_fp32"]["residual"]["misses"], 0)
        self.assertEqual(
            result["columns_vs_fp32"]["residual"]["misses_by_position"], [0, 0, 1, 0]
        )
        self.assertEqual(result["rows_vs_columns"]["output"]["misses"], 0)
        for key in ("rows_vs_fp32", "columns_vs_fp32"):
            self.assertEqual(result[key]["output"]["misses_by_position"], [1, 0, 0, 0])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
