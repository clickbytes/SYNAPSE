import subprocess
import tempfile
import unittest
from simulations.processor import (
    PROGRAM,
    assemble,
    disassemble,
    execute,
    fixture,
    compile_core,
    physical,
)
from simulations.events import simulate
from simulations.discovery import run
import numpy as np


class Processor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.exe = compile_core(temp.name)

    def test_encoding(self):
        code = assemble(PROGRAM)
        self.assertEqual(disassemble(code), PROGRAM)
        for bad in [
            code[:-1],
            code + b"1",
            b"\2" + code[1:],
            code[:4] + b"\1" + code[5:],
        ]:
            with self.assertRaises(ValueError):
                disassemble(bad)
        for bad in ["LOAD 256 0\nHALT", "HALT\nHALT", "ADD 0 1 2"]:
            with self.assertRaises(ValueError):
                assemble(bad)

    def test_memory(self):
        memory = np.ones((1, 4, 4))
        rows = execute(
            self.exe, "LOAD 1 0\nADD 1 1 1\nSTORE 1 1\nLOAD 2 1\nHALT", memory
        )
        self.assertEqual(rows[-2]["values"], [2] * 16)
        for source in ["LOAD 0 1", "ADD 1 1 1", "LOAD 1 0\nDEQUANT 0 1"]:
            with self.assertRaises(subprocess.CalledProcessError):
                execute(self.exe, source + "\nHALT", memory * 16)

    def test_layer(self):
        for seed in [17, 43, 101]:
            rows, _ = fixture(self.exe, seed)
            t = simulate(rows)
            self.assertEqual(
                (t["cycles"], t["external_bytes"], t["sram_bytes"]), (644, 640, 4672)
            )
            self.assertEqual(physical(t)["dynamic_pJ"], [44642, 178568])
        report = run(rows)
        self.assertEqual(len(report["points"]), 48)
        self.assertEqual(
            [
                len(x["flips"])
                for x in report["sensitivity"]
                if x["scenario"] == "equal_matrix"
            ],
            [22, 0],
        )
