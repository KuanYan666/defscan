"""Reproduce every number and both figures of the entry.

    python scripts/download_data.py          # about 90 MB, SkillCorner open data
    python scripts/run_all.py                # writes results/ (about 5 min on a laptop)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from defscan import pipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data", help="folder written by download_data.py")
ap.add_argument("--out", default="results")
ap.add_argument("--grid", type=float, default=5.0, help="cell size in metres")
ap.add_argument("--boot", type=int, default=200, help="match-bootstrap draws")
ap.add_argument("--seed", type=int, default=2026, help="seed of the held-out match draw")
a = ap.parse_args()
pipeline.run(a.data, a.out, a.grid, a.boot, a.seed)
