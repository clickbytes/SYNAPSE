"""Group timing signatures and test the registered witnesses and predictions."""

import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


BASE = ("p_base", "d_base")
PROBE_2 = ("p_c2", "p_m2", "d_c2", "d_m2")
PROBE_4 = ("p_c4", "p_m4", "d_c4", "d_m4")
WORK = ("pc", "pm", "dc", "dm")


def gather(row, fields):
    return tuple(row[field] for field in fields)


def groups(rows, signature):
    grouped = defaultdict(list)
    for row in rows:
        grouped[gather(row, signature)].append(row)
    return grouped


def varying(groups, value):
    return sum(len({value(row) for row in group}) > 1 for group in groups.values())


def main():
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        rows = [{key: Fraction(value) for key, value in row.items()} for row in csv.DictReader(file)]
    assert len(rows) == 81
    by_work = {gather(row, WORK): row for row in rows}
    ideal_gain = lambda row: row["ideal"] < row["serial"]
    constrained_gain = lambda row: row["constrained"] < row["serial"]
    ideal_winner = by_work[4, 1, 1, 4]
    ideal_tie = by_work[4, 1, 4, 2]
    constrained_tie = by_work[4, 2, 1, 4]
    assert gather(ideal_winner, BASE) == gather(ideal_tie, BASE) == (4, 4)
    assert ideal_gain(ideal_winner) and ideal_tie["ideal"] == ideal_tie["serial"]
    assert gather(ideal_winner, BASE + PROBE_2) == gather(constrained_tie, BASE + PROBE_2)
    assert constrained_gain(ideal_winner) and constrained_tie["constrained"] == constrained_tie["serial"]
    for row in rows:
        for c, m, tc, tm in (("pc", "pm", "p_c2", "p_m2"), ("dc", "dm", "d_c2", "d_m2")):
            assert (row[tc] < row[tm]) == (row[c] < row[m])
            assert (row[tc] == row[tm]) == (row[c] == row[m])
    groups_base = groups(rows, BASE)
    groups_2 = groups(rows, BASE + PROBE_2)
    groups_4 = groups(rows, BASE + PROBE_4)
    assert varying(groups_base, ideal_gain) > 0
    assert varying(groups_2, ideal_gain) == 0
    assert varying(groups_2, constrained_gain) > 0
    assert len(groups_4) == len(rows)
    for label, grouped in (("base", groups_base), ("r=2", groups_2), ("r=4", groups_4)):
        print(f"{label}: {len(grouped)} signatures, "
              f"{varying(grouped, ideal_gain)} ambiguous ideal gain, "
              f"{varying(grouped, constrained_gain)} ambiguous constrained gain, "
              f"{varying(grouped, lambda row: row['ideal'])} ambiguous ideal interval, "
              f"{varying(grouped, lambda row: row['constrained'])} ambiguous constrained interval")


if __name__ == "__main__":
    main()
