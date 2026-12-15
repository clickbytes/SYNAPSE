"""FP32 prefill oracle for the local Qwen3 GGUF layer conformance test."""

import numpy as np


def reference(tensors, x, layer=0):
    """Return token-major checkpoints for one layer starting at position zero."""
    from gguf import dequantize

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 2560 or not len(x):
        raise ValueError("expected a nonempty [tokens, 2560] input")
    n = len(x)

    def weight(name):
        return tensors[f"blk.{layer}.{name}.weight"]

    def project(a, name):
        matrix = weight(name)
        rows = len(matrix.data)
        result = np.empty((n, rows), dtype=np.float32)
        for start in range(0, rows, 128):
            block = slice(start, start + 128)
            w = dequantize(matrix.data[block], matrix.tensor_type)
            result[:, block] = a @ w.T
        return result

    def norm(a, name):
        rms = np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + np.float32(1e-6))
        return (a / rms) * weight(name).data

    positions = np.arange(n, dtype=np.float32)[:, None, None]
    theta = positions * np.power(np.float32(1e6), -np.arange(64, dtype=np.float32) / 64)
    cos, sin = np.cos(theta), np.sin(theta)

    def rotate(a):
        left, right = np.split(a, 2, axis=-1)
        return np.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)

    h = norm(x, "attn_norm")
    q = rotate(norm(project(h, "attn_q").reshape(n, 32, 128), "attn_q_norm"))
    k = rotate(norm(project(h, "attn_k").reshape(n, 8, 128), "attn_k_norm"))
    v = project(h, "attn_v").reshape(n, 8, 128)

    # Each KV head serves four consecutive query heads.
    queries = q.reshape(n, 8, 4, 128)
    scores = np.einsum("ighd,jgd->ijgh", queries, k) / np.sqrt(np.float32(128))
    scores[np.triu_indices(n, 1)] = -np.inf
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    attention = np.einsum("ijgh,jgd->ighd", probs, v).reshape(n, 4096)
    residual = x + project(attention, "attn_output")
    h = norm(residual, "ffn_norm")
    z = project(h, "ffn_gate")
    gate = z * np.exp(-np.logaddexp(0, -z))
    up = project(h, "ffn_up")
    output = residual + project(gate * up, "ffn_down")
    return {
        "q": q.reshape(n, -1), "k": k.reshape(n, -1), "v": v.reshape(n, -1),
        "attention": attention, "residual": residual, "gate": gate, "up": up,
        "output": output,
    }
