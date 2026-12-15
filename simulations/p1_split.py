"""Execute and check one layer rendezvous against archived private runs."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from gguf import GGUFReader
from simulations.packed import SHA, sha, execute, WIDTHS
from simulations.dispatch import ROOT, COST
from simulations.p1_reuse import read


def expected(pc):
    def archive(name):
        return [
            list(map(int, line.split()))
            for line in gzip.decompress(
                (ROOT / (name + ".gz")).read_bytes()
            ).splitlines()
        ]

    pair = archive("private-pair")
    rows = [r for r in pair if r[0] < 2]
    for lane, req in enumerate(COST["requests"]):
        for row in archive("private-" + str(req["token"])):
            if row[0] == 1 and row[2] < pc:
                rows.append([2 + lane, *row[1:]])
    rows.extend(r for r in pair if r[0] >= 2 and r[2] >= pc)
    return rows


def audit(folder, boundary):
    pc = boundary["next_pc"]
    rows = read(folder / "stream.txt")
    if rows != expected(pc):
        raise ValueError("counter or schedule mismatch")
    trace = np.fromfile(folder / "trace.f32", dtype="<f4").reshape(
        2, 2, sum(WIDTHS.values()) + 151936
    )
    hashes = [sha256(trace[:, i].tobytes()).hexdigest() for i in range(2)]
    if hashes != [r["sha256"] for r in COST["requests"]]:
        raise ValueError("context mismatch")
    payload = sum(row[8] for row in rows if row[0] >= 2)
    if (
        payload
        != 2 * boundary["weight"] + COST["lockstep_feedback_bytes"] - boundary["shared"]
    ):
        raise ValueError("payload mismatch")
    return dict(
        layer=boundary["layer"], next_pc=pc, feedback_bytes=payload, sha256=hashes
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--layer", type=int, choices=range(1, 37), default=7)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    point = json.loads((ROOT / "join.json").read_text())["boundaries"][args.layer - 1]
    if args.collect:
        m = Path("dist/q.gguf")
        if sha(m) != SHA:
            raise ValueError("model")
        t = {v.name: v for v in GGUFReader(m).tensors}
        args.folder.mkdir()
        execute(
            m,
            t,
            [1000, 1001, -1, -1],
            36,
            args.folder,
            args.folder / "stream.txt",
            group=2,
            contexts=2,
            split=point["next_pc"],
        )
    print(json.dumps(audit(args.folder, point), indent=2))
