"""Validate one proposed ordered fixed-token input schedule, without executing it."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.verify_captured_run import _decode_json


def check_fixed_token_input(path):
    raw = Path(path).read_bytes()
    document = _decode_json(raw, "fixed-token input")
    if (not isinstance(document, dict) or set(document) != {"schema", "vocab_size", "batches"}
            or document["schema"] != "m01-fixed-token-input/0.1"
            or type(document["vocab_size"]) is not int or document["vocab_size"] <= 0
            or not isinstance(document["batches"], list) or not document["batches"]):
        raise ValueError("invalid fixed-token input schema")
    phases = ("depth", "prefill", "decode")
    totals = {phase: {"batches": 0, "tokens": 0} for phase in phases}
    current_phase, next_position = -1, 0
    for batch in document["batches"]:
        if (not isinstance(batch, dict) or set(batch) != {"phase", "tokens"}
                or batch["phase"] not in phases or not isinstance(batch["tokens"], list) or not batch["tokens"]):
            raise ValueError("invalid input batch")
        phase = batch["phase"]
        if phase == "decode" and len(batch["tokens"]) != 1:
            raise ValueError("decode batches must contain one token")
        phase_index = phases.index(phase)
        if phase_index < current_phase:
            raise ValueError("phases must occur in depth, prefill, decode order")
        current_phase = phase_index
        totals[phase]["batches"] += 1
        for token in batch["tokens"]:
            if (not isinstance(token, dict) or set(token) != {"position", "token_id"}
                    or type(token["position"]) is not int or token["position"] != next_position
                    or type(token["token_id"]) is not int or not 0 <= token["token_id"] < document["vocab_size"]):
                raise ValueError("invalid token ID or noncontiguous position")
            next_position += 1
            totals[phase]["tokens"] += 1
    return {"schema": "m01-fixed-token-input-check/0.1", "input_sha256": hashlib.sha256(raw).hexdigest(),
            "vocab_size": document["vocab_size"], "total_tokens": next_position, "phases": totals,
            "scientific_acceptance": "unverified",
            "limitations": ["The vocabulary bound is a declaration and is not checked against a model.",
                            "Validation does not establish that either backend consumed these tokens.",
                            "This schedule does not establish numerical equivalence or benchmark timing."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 JSON fixed-token schedule")
    args = parser.parse_args(argv)
    try:
        result = check_fixed_token_input(args.input)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
