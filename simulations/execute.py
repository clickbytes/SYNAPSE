"""Run user ISA 1 assembly or bytecode against JSON memory tiles."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from simulations.events import simulate
from simulations.processor import assemble, compile_core, disassemble, execute, physical


def run(program, memory, config):
    source = disassemble(program)
    tiles = np.asarray(memory, dtype=np.float32)
    if (
        tiles.ndim != 3
        or tiles.shape[1:] != (4, 4)
        or len(tiles) > 256
        or not np.isfinite(tiles).all()
    ):
        raise ValueError("supply 1 to 256 finite FP32 4x4 tiles")
    with tempfile.TemporaryDirectory() as folder:
        rows = execute(compile_core(folder), source, tiles)
    timing = simulate(rows, **config)
    stores = {
        int(row["assembly"].split()[1]): row["values"]
        for row in rows
        if row["op"] == "STORE"
    }
    return dict(rows=rows, stores=stores, timing=timing, physical=physical(timing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("memory", type=Path)
    parser.add_argument("--config", type=json.loads, default={})
    args = parser.parse_args()
    code = (
        args.program.read_bytes()
        if args.program.suffix == ".bin"
        else assemble(args.program.read_text())
    )
    print(
        json.dumps(
            run(code, json.loads(args.memory.read_text()), args.config), allow_nan=False
        )
    )
