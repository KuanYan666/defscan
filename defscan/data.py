"""Download and load SkillCorner open data (A-League 2024/25).

Only the non-LFS files are needed: matches.json, {id}_match.json and
{id}_dynamic_events.csv. Raw tracking is not used.
"""
from __future__ import annotations

import json
import os
import urllib.request

import pandas as pd

RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"


def download(dest: str, overwrite: bool = False) -> list[int]:
    """Fetch matches.json and, per match, the match sheet and dynamic events."""
    os.makedirs(dest, exist_ok=True)
    idx = os.path.join(dest, "matches.json")
    if overwrite or not os.path.exists(idx):
        urllib.request.urlretrieve(f"{RAW}/matches.json", idx)
    ids = [m["id"] for m in json.load(open(idx))]
    for mid in ids:
        mdir = os.path.join(dest, "matches", str(mid))
        os.makedirs(mdir, exist_ok=True)
        for name in (f"{mid}_match.json", f"{mid}_dynamic_events.csv"):
            path = os.path.join(mdir, name)
            if overwrite or not os.path.exists(path):
                urllib.request.urlretrieve(f"{RAW}/matches/{mid}/{name}", path)
    return ids


def load(root: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, matches). events holds all dynamic events of all matches."""
    ms = json.load(open(os.path.join(root, "matches.json")))
    rows, evs = [], []
    for m in ms:
        mid = m["id"]
        sheet = json.load(open(os.path.join(root, "matches", str(mid), f"{mid}_match.json")))
        rows.append(dict(
            match_id=mid, date=m["date_time"][:10],
            home_id=sheet["home_team"]["id"], away_id=sheet["away_team"]["id"],
            home=m["home_team"]["short_name"], away=m["away_team"]["short_name"],
            home_score=sheet["home_team_score"], away_score=sheet["away_team_score"],
            pitch_length=sheet["pitch_length"], pitch_width=sheet["pitch_width"],
        ))
        ev = pd.read_csv(os.path.join(root, "matches", str(mid), f"{mid}_dynamic_events.csv"),
                         low_memory=False)
        evs.append(ev)
    matches = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    events = pd.concat(evs, ignore_index=True)
    return events, matches
