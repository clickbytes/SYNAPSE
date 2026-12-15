"""Tiny synthetic FP32 projection fixture; no execution or performance claim.

Logical W is 2x3 and X is 3x1 or 3x2. All tensors are serialized as
column-major IEEE-754 binary32 little-endian bytes. The one-column input is
exactly the prefix of the two-column input. Outputs are hand-derived for
Y = W @ X, without bias. A naive TF32 mantissa truncation of W[0,0] makes
the first output zero rather than 2**-15.
"""

import hashlib
import math
import struct


def _fp32(values):
    return struct.pack("<" + "f" * len(values), *values)


def projection_fixture():
    """Return immutable bytes and metadata for a reproducible synthetic case."""
    # W rows: [1 + 2**-15, -1, 2], [2, 3, -1]. X columns: [1, 1, 0], [2, -1, 1].
    w_values = (1 + 2**-15, 2, -1, 3, 2, -1)
    x_values = (1, 1, 0, 2, -1, 1)
    # Y columns: [2**-15, 5], [5 + 2**-14, 0].
    expected_values = (2**-15, 5, 5 + 2**-14, 0)
    tensors = {"w": _fp32(w_values), "x_n1": _fp32(x_values[:3]), "x_n2": _fp32(x_values),
               "expected_n1": _fp32(expected_values[:2]), "expected_n2": _fp32(expected_values)}
    # Sanity-check the hand calculation without relying on an external library.
    for column in range(2):
        for row in range(2):
            value = math.fsum(w_values[row + 2 * k] * x_values[k + 3 * column] for k in range(3))
            if value != expected_values[row + 2 * column]:
                raise AssertionError("projection fixture hand calculation mismatch")
    return {"schema": "synapse-projection-fixture/0.1", "evidence_class": "synthetic",
            "layout": "column-major", "dtype": "ieee754-binary32-little-endian",
            "operation": "Y = W @ X", "m": 2, "k": 3, "n_cases": (1, 2),
            "tensors": tensors, "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in tensors.items()},
            "limitations": ("Expected values are exact for this fixture; they do not establish backend correctness generally.",
                            "No timing, backend execution, or hardware performance is measured.")}
