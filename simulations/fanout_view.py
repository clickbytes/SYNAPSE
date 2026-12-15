"""Generate and audit the offline fanout comparison."""

import json
from hashlib import sha256
from pathlib import Path
from simulations.fanout import ROOT

PAGE = Path("dashboard/processor/fanout.html")


def read(key):
    return json.loads((ROOT / (key + ".json")).read_text(encoding="utf8"))


def data():
    report = read("model")
    report["comparisons"] += read("control")["root"]
    for key in ("numeric", "receivers", "selection", "validation", "stack", "native"):
        report[key] = read(key)
    if (
        report["validation"]["selection_sha256"]
        != sha256((ROOT / "selection.json").read_bytes()).hexdigest()
    ):
        raise ValueError("training lock changed")
    if report["selection"]["chosen"] != report["validation"]["chosen"]:
        raise ValueError("choice changed")
    for name, r in report["receivers"]["streams"].items():
        if r["sha256"] != report["numeric"][name + "_sha256"]:
            raise ValueError("activation hash")
    return report


def render():
    template = Path(__file__).with_name("fanout.html").read_text(encoding="utf8")
    if template.count("@DATA@") != 1:
        raise ValueError("template")
    return template.replace(
        "@DATA@",
        json.dumps(data(), separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    PAGE.write_text(render(), encoding="utf8")
