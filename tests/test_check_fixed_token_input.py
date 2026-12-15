import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.check_fixed_token_input import check_fixed_token_input


def schedule():
    return {"schema": "m01-fixed-token-input/0.1", "vocab_size": 10,
            "batches": [{"phase": "depth", "tokens": [{"position": 0, "token_id": 0}]},
                        {"phase": "prefill", "tokens": [{"position": 1, "token_id": 9}, {"position": 2, "token_id": 3}]},
                        {"phase": "decode", "tokens": [{"position": 3, "token_id": 4}]}]}


class TestCheckFixedTokenInput(unittest.TestCase):
    def test_schedule_and_exact_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            raw = json.dumps(schedule(), indent=2).encode()
            path.write_bytes(raw)
            result = check_fixed_token_input(path)
            self.assertEqual(result["input_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["total_tokens"], 4)
            self.assertEqual(result["phases"]["prefill"], {"batches": 1, "tokens": 2})
            path.write_text(json.dumps(schedule(), separators=(",", ":")))
            self.assertNotEqual(check_fixed_token_input(path)["input_sha256"], result["input_sha256"])

    def test_bad_positions_phases_ids_and_types(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            for change in (lambda d: d["batches"][1]["tokens"][0].update(position=2),
                           lambda d: d["batches"][2].update(phase="depth"),
                           lambda d: d["batches"][1]["tokens"][0].update(token_id=10),
                           lambda d: d["batches"][1]["tokens"][0].update(token_id=True),
                           lambda d: d["batches"][2]["tokens"].append({"position": 4, "token_id": 5}),
                           lambda d: d["batches"][0].update(tokens=[]),
                           lambda d: d.update(vocab_size=True),
                           lambda d: d.update(sequence_id="second")):
                document = copy.deepcopy(schedule())
                change(document)
                path.write_text(json.dumps(document))
                with self.assertRaises(ValueError):
                    check_fixed_token_input(path)
            path.write_text('{"schema":"a","schema":"b"}')
            with self.assertRaises(ValueError):
                check_fixed_token_input(path)
