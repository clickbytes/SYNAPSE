"""P1 block and compiler tests without model files."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
from gguf import GGMLQuantizationType as Type, dequantize
from simulations.packed import compile_program, OPS
import subprocess
import struct


class Packed(unittest.TestCase):
    def test_program(self):
        names = ["token_embd.weight", "output_norm.weight"]
        for i in range(36):
            names.extend(
                f"blk.{i}.{w}.weight"
                for w in "attn_q attn_k attn_q_norm attn_k_norm attn_v attn_norm attn_output ffn_norm ffn_up ffn_down ffn_gate".split()
            )
        code, ops = compile_program(dict.fromkeys(names), 36)
        self.assertEqual(len(ops), 697)
        self.assertEqual([o[-1] for o in ops if o[0] == "KV_WRITE"], list(range(36)))
        self.assertEqual(code[:2], b"P\1")
        self.assertEqual(len(code), 2 + 6 * len(ops))
        with self.assertRaises(ValueError):
            compile_program({}, 37)

    def test_packed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "p.exe"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-ffp-contract=off",
                    Path(__file__).with_name("packed.cpp"),
                    "-o",
                    exe,
                ],
                check=True,
            )
            model, program, trace = [root / x for x in ("m", "p", "t")]

            def ins(op):
                return struct.pack("<BBBBH", OPS.index(op), 0, 0, 0, 0)

            program.write_bytes(b"P\1" + ins("EMBED") + ins("TRACE") + ins("HALT"))
            for kind, size, start in [(Type.Q6_K, 210, 208), (Type.Q4_K, 144, 0)]:
                data = np.random.default_rng(17).integers(
                    256, size=(64, size), dtype="u1"
                )
                data[:, start : start + 2] = [0, 48]
                if size == 144:
                    data[:, 2:4] = [0, 36]
                model.write_bytes(data.tobytes())

                def call(tokens):
                    return subprocess.run(
                        [exe, model, program, trace],
                        input=f"1\n0 64 256 {size}\n{tokens}\n".encode(),
                        capture_output=True,
                    )

                self.assertEqual(call(" ".join(map(str, range(64)))).returncode, 0)
                expected = dequantize(data, kind)
                np.testing.assert_array_equal(
                    np.fromfile(trace, dtype="<u4"), expected.view("<u4").ravel()
                )
                self.assertNotEqual(call("64").returncode, 0)
                self.assertNotEqual(call("-1").returncode, 0)
                model.write_bytes(b"")
                self.assertNotEqual(call("0").returncode, 0)

    def test_grouped_attention_prefix(self):
        # Identical first two inputs must be independent of the last lane.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "p.exe"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-ffp-contract=off",
                    Path(__file__).with_name("packed.cpp"),
                    "-o",
                    exe,
                ],
                check=True,
            )
            model, program, trace, log = [root / x for x in ("m", "p", "t", "log")]

            def ins(op, d=0, a=0, b=0, i=0):
                return struct.pack("<BBBBH", OPS.index(op), d, a, b, i)

            program.write_bytes(
                b"P\1"
                + ins("EMBED")
                + ins("EMBED", 1, i=1)
                + ins("KV_WRITE", 0, 1, 1)
                + ins("ATTENTION", 2)
                + ins("TRACE", 0, 2)
                + ins("HALT")
            )
            blocks = np.random.default_rng(42).integers(256, size=(60, 144), dtype="u1")
            blocks[:, :4] = [0, 16, 0, 20]
            model.write_bytes(blocks.tobytes())

            def run(group, tokens, contexts=1):
                text = f"2\n0 3 4096 144\n6912 3 1024 144\n{tokens}\n"
                subprocess.run(
                    [exe, model, program, trace, log, str(group), str(contexts)],
                    input=text.encode(),
                    check=True,
                )
                return trace.read_bytes()

            serial = run(1, "0 1 2")
            self.assertEqual(serial, run(3, "0 1 2"))
            self.assertEqual(serial[: 2 * 4096 * 4], run(3, "0 1 0")[: 2 * 4096 * 4])

            def lanes(ids):
                return np.frombuffer(run(2, ids, 2), dtype="u4").reshape(3, 2, 4096)

            paired = lanes("0 2 1 1 2 0")
            self.assertEqual(paired[:, 0].tobytes(), serial)
            self.assertEqual(paired[:, 1].tobytes(), run(1, "2 1 0"))
            np.testing.assert_array_equal(paired[:, 0], lanes("0 0 1 0 2 0")[:, 0])
