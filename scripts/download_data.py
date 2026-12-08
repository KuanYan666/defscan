"""Download the SkillCorner A-League 2024/25 open data used here (no tracking files)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from defscan import data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dest", default="data")
a = ap.parse_args()
ids = data.download(a.dest)
print(f"{len(ids)} matches in {a.dest}")
