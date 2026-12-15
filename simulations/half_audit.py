"""Audit the registered mixed-precision smoke run against the frozen FP32 path."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from simulations.residency import ROOT
from simulations.p1_reuse import read


def check_metrics(data):
    ref = json.loads((ROOT / "online-check.json").read_text())
    for k in ("tokens", "argmax", "model", "layers", "instructions_per_token"):
        if data[k] != ref[k]:
            raise ValueError(k)
    if data["kv"] != "FP16" or data["failed_positions"]:
        raise ValueError("precision")
    for m, top in zip(data["endpoints"], ref["argmax"], strict=True):
        if not (
            0 <= m["rmse"] <= 0.15
            and 0 <= m["maximum"] <= 2
            and 0.999 <= m["cosine"] <= 1.0000001
            and m["reference_top"] == top
        ):
            raise ValueError("endpoint")


def audit(path):
    data = json.loads((path / "check.json").read_text())
    check_metrics(data)
    raw = (path / "trace.f32").read_bytes()
    if (
        sha256(raw).hexdigest()
        != json.loads((path / "execution.json").read_text())["trace_sha256"]
    ):
        raise ValueError("hash")
    actual = np.frombuffer(raw, dtype="<f4").reshape(4, -1)
    if (
        not np.isfinite(actual).all()
        or actual[:, -151936:].argmax(1).tolist() != data["argmax"]
    ):
        raise ValueError("logits")
    q = actual[:, :4096].reshape(4, 8, 4, 128).astype(float)
    k, v = [
        x.astype("f2").astype(float).reshape(4, 8, 128)
        for x in np.split(actual[:, 4096:6144], 2, axis=1)
    ]
    scores = np.einsum("ighd,jgd->ijgh", q, k) / np.sqrt(128)
    scores[np.triu_indices(4, 1)] = -np.inf
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    ref = np.einsum("ijgh,jgd->ighd", probs, v).reshape(4, 4096)
    y = actual[:, 6144:10240]
    np.testing.assert_allclose(y, ref, rtol=2e-5, atol=2e-5)
    baseline = read(ROOT / "p1/stream.txt")
    rows = read(path / "stream.txt")
    if not all(
        a[:-1] == b[:-1] and a[-1] == 2 * b[-1]
        for a, b in zip(baseline, rows, strict=True)
    ):
        raise ValueError("traffic")
    return dict(
        fp32_bytes=sum(row[-1] for row in baseline),
        fp16_bytes=sum(row[-1] for row in rows),
        rounded_attention_max_abs=float(abs(y - ref).max()),
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
