"""Optional gguf==0.19.0 conformance check. No model or GPU required."""

import subprocess
import tempfile
import numpy as np
from gguf.quants import Q4_K
from simulations.processor import compile_core


def check():
    blocks = np.random.default_rng(17).integers(256, size=(64, 144), dtype=np.uint8)
    blocks[:, :4] = (
        np.array(
            [[0.125, 0.0625], [0.00001, -0.002], [0, 0.5], [3.14, 1.1]], dtype="<f2"
        )
        .view("u1")
        .repeat(16, axis=0)
    )
    expected = Q4_K.dequantize_blocks(blocks)
    with tempfile.TemporaryDirectory() as folder:
        cmd = [compile_core(folder), "--q4k"]
        out = subprocess.check_output(cmd, input=blocks.tobytes())
        actual = np.fromstring(out.decode(), sep=" ", dtype=np.float32).reshape(
            expected.shape
        )
        np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))
        for data in [bytes(143), bytes([0, 124]) + bytes(142)]:
            if not subprocess.run(cmd, input=data).returncode:
                raise AssertionError("bad block accepted")
    print(actual.size, "FP32 bit patterns matched")


if __name__ == "__main__":
    check()
