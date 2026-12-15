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
