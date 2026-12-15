"""Generate the private-service and interruption explorer from recorded cases."""

from pathlib import Path
import argparse
import json
from simulations.sharing_replay import load

OUTPUT = Path("dashboard/processor/sharing.html")


def render():
    d = load("service")
    stream = load("private")
    fragments = load("fragments")
    late = []
    for name in ("interrupt", "transfer"):
        screen = load(name)
        for r in screen["cases"]:
            if (r["period"], r["switch"]) != (4, 4096):
                continue
            (log,) = [
                e["events"]
                for e in screen["examples"]
                if all(e[k] == r[k] for k in ("organization", "bus", "delay"))
            ]
            late.append(dict(r, events=log))
    data = dict(
        cases=[r for r in d["cases"] if r["scale"] == 2],
        bounds=d["bounds"],
        gate=d["simultaneous"],
        late=late,
        storage=d["storage"],
        functional=stream,
        fragments=fragments,
    )
    template = Path(__file__).with_name("sharing.html").read_text(encoding="utf8")
    return template.replace(
        "@DATA@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    html = render()
    if p.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != html:
            raise ValueError("stale dashboard")
        print("Sharing view matches receipts.")
    else:
        OUTPUT.write_text(html, encoding="utf8", newline="\n")
