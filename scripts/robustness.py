"""Re-run the analysis under alternative settings and tabulate the headline numbers.

Usage: python scripts/robustness.py --data data --out results/robustness
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from defscan import pipeline  # noqa: E402

VARIANTS = {
    "baseline (5 m grid)": dict(),
    "3 m grid": dict(grid_size=3.0),
    "drop unlocated stops": dict(stop_rule="drop_unlocated"),
    "test split seed 1": dict(seed=1),
    "test split seed 7": dict(seed=7),
}


def summarise(name, r):
    st, lad, tm = r["settings"]["chosen"], r["ladder"], r["teams"]
    row = {"variant": name, "dwell": st["dwell"], "sigma_map": st["sigma_map"], "logistic_C": st["logistic_C"]}
    for k in ("original", "map", "reference", "passes", "tracking", "xpass"):
        row[f"auc_{k}"] = lad[k]["auc"]
    for k in ("original", "map", "reference", "passes", "tracking"):
        row[f"option_ps_{k}"] = lad[k]["option_ps"]
    row["teams_positioning_r"] = tm["positioning"]["pearson"]
    row["teams_structure_r"] = tm["structure"]["pearson"]
    row["medium_forward_over_lateral_map"] = r["anisotropy"]["medium_block"]["map_forward_over_lateral"]
    row["medium_forward_over_lateral_tracking"] = r["anisotropy"]["medium_block"]["tracking_forward_over_lateral"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--boot", type=int, default=20)
    a = ap.parse_args()
    rows = []
    for name, kw in VARIANTS.items():
        sub = os.path.join(a.out, name.replace(" ", "_").replace("(", "").replace(")", ""))
        r = pipeline.run(a.data, sub, B=a.boot, figures_too=False, extras=False, **kw)
        rows.append(summarise(name, r))
        pd.DataFrame(rows).round(3).to_csv(os.path.join(a.out, "robustness.csv"), index=False)
    print(pd.DataFrame(rows).round(3).T.to_string())


if __name__ == "__main__":
    main()
