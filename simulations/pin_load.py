"""Extract registered Nangate loads and count transitions on a held data bus."""

import hashlib
import math
from pathlib import Path
import re


LIBRARY_SHA256 = "8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1"


def _one(pattern, text):
    matches = re.findall(pattern, text)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one match for {pattern}")
    return matches[0]


def _block(text, kind, name):
    header = _one(rf"\b{kind}\s*\(\s*{name}\s*\)\s*{{", text)
    start = text.index(header) + len(header)
    depth = 1
    for token in re.finditer(r'[{}]|"[^"]*"', text[start:]):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if not depth:
                return text[start : start + token.start()]
    raise ValueError(f"unterminated {kind} {name}")


def _field(text, key):
    return _one(rf"\b{key}\s*:\s*([^;]+);", text).strip()


def _positive(text, key):
    value = float(_field(text, key))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {key}")
    return value


def parse(path: Path) -> dict:
    """Read only the registered typical Liberty file, in fF and volts."""
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != LIBRARY_SHA256:
        raise ValueError("unexpected Liberty SHA-256")
    text = re.sub(r"/\*.*?\*/", "", data.decode("utf-8"), flags=re.S)
    units = _one(r"\bcapacitive_load_unit\s*\(([^)]*)\)\s*;", text)
    if units.replace(" ", "") != "1,ff" or _field(text, "voltage_unit") != '"1V"':
        raise ValueError("expected 1 fF and 1 V units")
    d = _block(_block(text, "cell", "DFF_X1"), "pin", "D")
    z = _block(_block(text, "cell", "BUF_X1"), "pin", "Z")
    if _field(d, "direction") != "input" or _field(z, "direction") != "output":
        raise ValueError("wrong pin direction")
    return dict(
        sha256=digest,
        pin_ff=_positive(d, "capacitance"),
        max_ff=_positive(z, "max_capacitance"),
        volts=_positive(text, "nom_voltage"),
    )


def transitions(data: bytes, width: int, repetitions: int = 1) -> tuple[int, int]:
    """Count rising and falling bits from zero, with width in whole bytes.

    Subsequent packets start with the previous final beat still driven.
    No zero padding or transition to idle is charged.
    """
    if any(type(n) is not int or n < 1 for n in (width, repetitions)):
        raise ValueError("width and repetitions must be positive integers")
    if not data or len(data) % width:
        raise ValueError("expected a nonempty stream of whole beats")
    first = previous = int.from_bytes(data[:width], "little")
    rises = falls = 0
    for i in range(width, len(data), width):
        current = int.from_bytes(data[i : i + width], "little")
        rises += (current & ~previous).bit_count()
        falls += (previous & ~current).bit_count()
        previous = current
    return (
        first.bit_count()
        + repetitions * rises
        + (repetitions - 1) * (first & ~previous).bit_count(),
        repetitions * falls + (repetitions - 1) * (previous & ~first).bit_count(),
    )
