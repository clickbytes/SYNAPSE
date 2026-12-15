"""Check Q-0008 predictions and count strict improvements."""

import csv
from collections import Counter
from fractions import Fraction

from run import ROOT


def main():
    counts = Counter()
    with (ROOT / "results.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            pc, pm, dc, dm = (int(row[key]) for key in ("p_compute", "p_memory", "d_compute", "d_memory"))
            serial, split = Fraction(row["serial_interval"]), Fraction(row["split_interval"])
            bound = max(pc + dc, pm + dm)
            counts["rows"] += 1
            if split < bound:
                raise SystemExit(f"prediction 1 contradicted: {row}")
            if row["allocation"] == "fixed":
                counts["fixed_improvements"] += split < serial
                continue
            opposing = (pc - pm) * (dc - dm) < 0
            if split != bound or (split < serial) != opposing:
                raise SystemExit(f"prediction 1 or 2 contradicted: {row}")
            if (pc, pm, dc, dm) == (4, 1, 1, 4):
                if not (Fraction(row["split_1"]) > Fraction(row["serial_1"])
                        and Fraction(row["split_2"]) < Fraction(row["serial_2"])):
                    raise SystemExit(f"prediction 3 contradicted: {row}")
                print("complementary control: serial/split burst 1 =", row["serial_1"], row["split_1"],
                      "and burst 2 =", row["serial_2"], row["split_2"])
            if (pc, pm, dc, dm) == (4, 1, 4, 2):
                if split != serial or Fraction(row["split_8"]) <= Fraction(row["serial_8"]):
                    raise SystemExit(f"prediction 3 contradicted: {row}")
            counts["proportional"] += 1
            counts["proportional_improvements"] += split < serial
    expected_counts = (810, 81)
    if (counts["rows"], counts["proportional"]) != expected_counts:
        raise SystemExit(f"incomplete grid: {counts}")
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()
