"""One synthetic Q4_0 block; not a GGUF parser or backend validation."""

import hashlib
import struct


def q4_0_fixture():
    """Return exact little-endian fixture bytes and their SHA-256 digests."""
    # First tied extremum is -8, so the reference scale is +1.
    inputs = (-8.0, 0.5, -0.5, 7.5) + (0.0,) * 12 + (8.0, -1.5, 1.5, -7.5) + (0.0,) * 12
    decoded = (-8.0, 1.0, 0.0, 7.0) + (0.0,) * 12 + (7.0, -1.0, 2.0, -7.0) + (0.0,) * 12
    packed = bytes.fromhex("003c f0 79 a8 1f " + "88 " * 12)
    # Check only this fixture by decoding the stored scale and the two halves.
    scale, = struct.unpack_from("<e", packed)
    nibbles = packed[2:]
    reconstructed = tuple(((value & 15) - 8) * scale for value in nibbles) + tuple(
        ((value >> 4) - 8) * scale for value in nibbles)
    if reconstructed != decoded:
        raise AssertionError("Q4_0 fixture nibble decoding mismatch")
    tensors = {"input_fp32_le": struct.pack("<32f", *inputs), "q4_0_block": packed,
               "decoded_fp32_le": struct.pack("<32f", *decoded)}
    return {"schema": "synapse-q4-0-fixture/0.1", "evidence_class": "synthetic",
            "format": "Q4_0, 32 values, little-endian binary16 scale and 16 packed bytes",
            "tensors": tensors, "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in tensors.items()},
            "limitations": ("This fixture is not a general quantizer or GGUF parser.",
                            "No CPU or CUDA backend execution or performance is established.")}
