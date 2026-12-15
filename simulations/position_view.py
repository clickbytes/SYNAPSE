"""Generate or check the standalone stack and numerical results explorer."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments" / "positions"
OUTPUT = ROOT / "dashboard" / "processor" / "positions.html"


def _waves(screen):
    """Keep resource counters but leave raw instruction samples in the receipts."""
    for row in screen["rows"]:
        wave = row.get("wave", {})
        yield {
            key: row.get(key)
            for key in (
                "length",
                "balanced",
                "contexts",
                "words",
                "issue",
                "adder",
                "legal",
                "peak_words",
                "cycles",
                "dual",
                "idle",
            )
        } | {"conflicts": wave.get("refusals", {}).get("writeback")}


def render(folder=SOURCE):
    def read(name):
        return json.loads((folder / f"{name}.json").read_text(encoding="utf8"))

    study = read("writeback")
    screens = {
        "single": read("pipeline"),
        "parity": study["parity"],
        "dual": study["dual"],
    }
    data = {
        "points": {name: screen["points"] for name, screen in screens.items()},
        "waves": {name: list(_waves(screen)) for name, screen in screens.items()},
        "area": read("area"),
        "real": read("real"),
        "numeric": read("numeric"),
    }
    template = Path(__file__).with_name("positions.html").read_text(encoding="utf8")
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    return template.replace("@DATA@", encoded.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    html = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf8") != html:
            raise SystemExit(
                "Stale positions explorer. Run python -m simulations.position_view"
            )
        print("Positions explorer matches archived inputs and template.")
    else:
        OUTPUT.write_text(html, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
