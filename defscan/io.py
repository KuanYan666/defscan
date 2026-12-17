"""Load passes from any provider that kloppy reads (StatsBomb, Wyscout, Opta, Sportec, ...).

    from kloppy import statsbomb
    import defscan

    ds = statsbomb.load_open_data(match_id=3788741)
    passes = defscan.from_kloppy(ds, match_id=3788741)
    defscan.directional_scan(passes)

kloppy (https://kloppy.pysport.org) is the PySport package that turns every
major event feed into one data model. It is an optional dependency:
``pip install "defscan[kloppy]"``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tables import L_STD, W_STD


def from_kloppy(dataset, match_id=None, open_play_only: bool = True) -> pd.DataFrame:
    """One row per pass of a kloppy EventDataset, in the table defscan expects.

    Coordinates are turned into metres on the 105 x 68 m pitch with every team
    attacking towards x = 105. A pass is stopped (1) when kloppy marks it
    INCOMPLETE, that is the ball went to the other team; completed passes are 0;
    passes that went out of play or were offside are dropped, since no defender
    ended them. High passes are marked lofted. With ``open_play_only`` the
    restarts (throw-ins, corners, free kicks, goal kicks, kick-offs) are left out.

    Columns: sx, sy, ex, ey, stopped, lofted, match_id, att_team, def_team, period.
    A list of datasets gives one table, with match_id taken from each dataset."""
    if isinstance(dataset, (list, tuple)):
        ids = match_id if match_id is not None else [None] * len(dataset)
        return pd.concat([from_kloppy(d, m, open_play_only) for d, m in zip(dataset, ids)], ignore_index=True)
    try:
        from kloppy.domain import EventType, PassResult, PassType, SetPieceQualifier
    except ImportError as e:  # pragma: no cover
        raise ImportError('from_kloppy needs kloppy: pip install "defscan[kloppy]"') from e

    ds = dataset.transform(to_orientation="ACTION_EXECUTING_TEAM", to_coordinate_system="kloppy")
    teams = list(ds.metadata.teams)
    if match_id is None:
        match_id = ds.metadata.game_id if ds.metadata.game_id is not None else 0
    rows = []
    for e in ds.events:
        if e.event_type != EventType.PASS or e.result not in (PassResult.COMPLETE, PassResult.INCOMPLETE):
            continue
        if e.coordinates is None or e.receiver_coordinates is None:
            continue
        if open_play_only and e.get_qualifier_value(SetPieceQualifier) is not None:
            continue
        types = _pass_types(e)
        other = [t for t in teams if t is not e.team]
        rows.append((e.coordinates.x, e.coordinates.y, e.receiver_coordinates.x, e.receiver_coordinates.y,
                     int(e.result == PassResult.INCOMPLETE), int(PassType.HIGH_PASS in types),
                     _name(e.team), _name(other[0]) if other else None, e.period.id))
    P = pd.DataFrame(rows, columns=["nx0", "ny0", "nx1", "ny1", "stopped", "lofted", "att_team", "def_team", "period"])
    # kloppy's own system: x and y from 0 to 1, origin top left, y pointing down
    P["sx"] = np.clip(P.pop("nx0") * L_STD, 0, L_STD)
    P["sy"] = np.clip((1 - P.pop("ny0")) * W_STD, 0, W_STD)
    P["ex"] = np.clip(P.pop("nx1") * L_STD, 0, L_STD)
    P["ey"] = np.clip((1 - P.pop("ny1")) * W_STD, 0, W_STD)
    P["match_id"] = match_id
    return P[["sx", "sy", "ex", "ey", "stopped", "lofted", "match_id", "att_team", "def_team", "period"]]


def _pass_types(e):
    from kloppy.domain import PassQualifier
    return {q.value for q in (e.qualifiers or []) if isinstance(q, PassQualifier)}


def _name(team):
    return None if team is None else (team.name or str(team.team_id))
