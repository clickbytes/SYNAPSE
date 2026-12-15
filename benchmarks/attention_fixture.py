"""Synthetic single-query causal GQA fixture; no backend execution or timing."""

import hashlib
import struct


def attention_fixture():
    """Return exact FP32-LE bytes for explicitly ordered small tensors."""
    # Four query heads, one query at absolute position 2, two KV heads, D=1.
    # Queries/keys are zero, so allowed logits are equal and softmax weights 1/3.
    # Position 3 is future and its sentinel must not affect either group.
    queries = (0.0, 0.0, 0.0, 0.0)  # [query_head, component]
    keys = (0.0,) * 8  # [position, kv_head, component]
    values = (0.0, 3.0, 3.0, 6.0, 6.0, 9.0, 999.0, -999.0)
    expected = (3.0, 3.0, 6.0, 6.0)  # head map [0,0,1,1]

    tensors = {"query_fp32_le": struct.pack("<4f", *queries), "key_fp32_le": struct.pack("<8f", *keys),
               "value_fp32_le": struct.pack("<8f", *values), "expected_fp32_le": struct.pack("<4f", *expected)}
    return {"schema": "synapse-attention-fixture/0.1", "evidence_class": "synthetic",
            "dtype": "ieee754-binary32-little-endian", "layout": "row-major", "query_position": 2,
            "key_positions": (0, 1, 2, 3), "query_heads": 4, "kv_heads": 2,
            "head_to_kv": (0, 0, 1, 1), "head_dimension": 1,
            "query_axes": ("query_head", "component"), "kv_axes": ("position", "kv_head", "component"),
            "output_axes": ("query_head", "component"), "causal_rule": "key_position <= query_position",
            "tensors": tensors, "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in tensors.items()},
            "limitations": ("One hand-derived shape and exact equal logits do not establish general attention correctness.",
                            "No backend execution, timing, placement or model-quality evidence is supplied.")}
