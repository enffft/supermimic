import csv
import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent
for prefix, name in [("probe", "slip"), ("gpu", "gpu")]:
    with (root / (name + ".csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "worlds slope mode dual collision clean_1s max_s_mean point_max_s_mean ignore_max_s_mean ever_1s point_1s ignore_1s finish point_finish ignore_finish eligible_steps bad_center bad_point".split()
        )
        for path in sorted(root.glob(prefix + "-*.json")):
            x = json.loads(path.read_text())
            o = x["out"]
            p = np.array(x["peak"])
            e = np.array(x["end"])
            assert (e[:, 0] >= 100).sum() == o["finish_stable"]
            assert abs(p[:, 0].sum() / 50 - o["hold_duration"]) < 1e-3
            row = [
                x["n"],
                x["s"],
                x["mode"],
                int(o["dual_region_support"]),
                int(o["collision"]),
                int(o["brace_success"]),
                *(p.mean(0) / 50).round(3),
                *(p >= 50).sum(0),
                *(e >= 100).sum(0),
                x["count"],
                *x["bad"],
            ]
            w.writerow(row)
