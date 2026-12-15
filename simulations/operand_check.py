"""Synthesize and evaluate all combinational output bits over packed P1 blocks."""

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from gguf import GGUFReader, dequantize
from benchmarks.paired import sha, SHA

SOURCE = Path(__file__).with_name("logic") / "packed_operand.v"


def synthesize(six, lanes):
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    if not tool:
        raise RuntimeError("missing Yosys")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(SOURCE, Path(tmp) / "input.v")
        script = f"read_verilog -sv input.v; chparam -set SIX {int(six)} -set LANES {lanes} packed_operand; synth -top packed_operand -noabc; check -assert; write_json output.json"
        subprocess.run([tool, "-q", "-p", script], cwd=tmp, check=True, timeout=180)
        net = json.loads((Path(tmp) / "output.json").read_text())
    return net["modules"]["packed_operand"]


def evaluate(net, blocks, lanes):
    # Each Python integer is a bit plane over independent input transactions.
    ports = net["ports"]
    batches = 256 // lanes
    size = len(blocks) * batches
    mask = (1 << size) - 1
    wires = {"0": 0, "1": mask}

    def drive(name, values):
        bits = np.unpackbits(values, axis=1, bitorder="little")
        for pin, column in zip(ports[name]["bits"], bits.T, strict=True):
            wires[pin] = int.from_bytes(
                np.packbits(column, bitorder="little").tobytes(), "little"
            )

    drive("data", np.repeat(blocks, batches, axis=0))
    drive("index", np.tile(np.arange(0, 256, lanes, dtype="u1"), len(blocks))[:, None])
    producers = {cell["connections"]["Y"][0]: cell for cell in net["cells"].values()}

    def bit(pin):
        if pin not in wires:
            cell = producers[pin]

            def get(name):
                return bit(cell["connections"][name][0])

            a = get("A")
            kind = cell["type"]
            if kind == "$_NOT_":
                v = a ^ mask
            elif kind == "$_MUX_":
                v = a ^ ((a ^ get("B")) & get("S"))
            elif kind == "$_XOR_":
                v = a ^ get("B")
            elif kind == "$_AND_":
                v = a & get("B")
            elif kind == "$_OR_":
                v = a | get("B")
            else:
                raise ValueError(kind)
            wires[pin] = v
        return wires[pin]

    def output(name, width):
        pins = ports[name]["bits"]
        values = np.zeros((size, len(pins) // width), dtype=np.int32)
        for i, pin in enumerate(pins):
            raw = bit(pin).to_bytes((size + 7) // 8, "little")
            values[:, i // width] |= np.unpackbits(
                np.frombuffer(raw, "u1"), bitorder="little"
            )[:size].astype("i4") << (i % width)
        return values

    words = output("products", 14)
    return ((words ^ 8192) - 8192).reshape(-1, 256), np.repeat(
        output("minimum", 6), lanes, axis=1
    ).reshape(-1, 256)


def check(net, blocks, kind, lanes):
    product, minimum = evaluate(net, blocks, lanes)
    scale = blocks[:, 208:210] if kind.name == "Q6_K" else blocks[:, :2]
    actual = scale.copy().view("<f2").astype("f") * product.astype("f")
    if kind.name == "Q4_K":
        actual -= blocks[:, 2:4].copy().view("<f2").astype("f") * minimum.astype("f")
    expected = dequantize(blocks, kind)
    np.testing.assert_array_equal(actual, expected)
    counts = Counter(c["type"] for c in net["cells"].values())
    return dict(
        format=kind.name,
        lanes=lanes,
        values=actual.size,
        cells=dict(sorted(counts.items())),
        total=sum(counts.values()),
        block_bits=blocks.shape[1] * 8,
        refill_cycles=(blocks.shape[1] + 127) // 128,
    )


def run(model):
    if sha(model) != SHA:
        raise ValueError("model")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    rows = []
    for six, name, stride in [(False, "q", 144), (True, "v", 210)]:
        tensor = tensors[f"blk.0.attn_{name}.weight"]
        real = tensor.data.reshape(-1, stride)[:64].copy()
        synthetic = np.random.default_rng(17).integers(
            256, size=(64, stride), dtype="u1"
        )
        if six:
            synthetic[:, 208:210] = [0, 48]
        else:
            synthetic[:, :4] = [0, 48, 0, 36]
        blocks = np.concatenate([real, synthetic])
        for lanes in (1, 16):
            rows.append(
                check(synthesize(six, lanes), blocks, tensor.tensor_type, lanes)
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(run(Path("dist/q.gguf")), indent=2))
