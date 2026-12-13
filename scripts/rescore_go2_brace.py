"""Compare only observed paths. No new dynamics, value function or training."""

import csv
import sys
from pathlib import Path


def main():
    with Path(sys.argv[1]).open() as f:
        rows = [
            {k: float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
            if row["start"] == "0"
        ]
    refs = {(r["slope"], r["world"]): r for r in rows if r["seed"] == 0}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "slope",
            "group",
            "pairs",
            "original",
            "tracking_25pct",
            "foot_progress_x2",
            "both",
            "no_head_cost",
            "no_target_rate",
            "no_slip",
            "no_work",
        ]
    )
    for slope in [15, 40, 60, 90, 0]:
        groups = {"closer": [], "farther": [], "invalid": [], "other": []}
        for row in rows:
            if not row["seed"] or (slope and row["slope"] != slope):
                continue
            base = refs[row["slope"], row["world"]]
            d = {k: v - base[k] for k, v in row.items()}
            assert d["initial"] == 0 and base["steps"] == 50 and base["wall/invalid"] == 0
            if row["wall/invalid"] < 0 or row["steps"] < 50:
                group = "invalid"
            elif d["gain"] > 0.01:
                group = "closer"
            elif d["gain"] < -0.01:
                group = "farther"
            else:
                group = "other"
            track = -0.75 * (d["climb/yaw"] + d["climb/linear"])
            foot = d["wall/progress"]
            groups[group].append(
                [
                    d["total"] + m > 0
                    for m in (
                        0,
                        track,
                        foot,
                        track + foot,
                        -d["head_cost"],
                        -d["climb/target_rate"],
                        -d["climb/slip"],
                        -d["climb/work"],
                    )
                ]
            )
        for label, values in groups.items():
            if values:
                writer.writerow(
                    [slope or "all", label, len(values), *map(sum, zip(*values, strict=True))]
                )


if __name__ == "__main__":
    main()
