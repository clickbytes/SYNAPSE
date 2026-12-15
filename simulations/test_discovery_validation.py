import json
import unittest
from simulations.discovery_validation import LOCK, ROOT
from simulations.discovery_view import render


class HoldoutTest(unittest.TestCase):
    def test_receipt(self):
        data = json.loads((ROOT / "validation.json").read_text())
        self.assertEqual(len(data["cases"]), 20)
        counts = [0, 0]
        for x in data["cases"]:
            scores = {
                key: (r["cycles"], r["backing"], r["link"])
                for key, r in x["points"].items()
            }
            self.assertEqual(len(scores), 36)
            best = min(v[0] for v in scores.values())
            self.assertEqual(
                set(x["fastest"]), {k for k, v in scores.items() if v[0] == best}
            )
            expected = {
                k
                for k, v in scores.items()
                if not any(
                    w != v and all(a <= b for a, b in zip(w, v))
                    for w in scores.values()
                )
            }
            self.assertEqual(set(x["frontier"]), expected)
            for i, k in enumerate(LOCK):
                counts[i] += int(k in expected)
        self.assertEqual(counts, [13, 20])
        self.assertFalse(data["always_fastest"])
        for i, row in enumerate(data["native"]):
            self.assertTrue(row["accounted"])
            self.assertEqual(row["partial_bytes"], i * 327680)
            self.assertEqual(row["error"]["misses"], 0)
            self.assertEqual(row["error"]["values"], 10240)

    def test_offline(self):
        self.assertEqual(
            render(),
            (ROOT.parents[1] / "dashboard/processor/discovery.html").read_text(
                encoding="utf8"
            ),
        )
