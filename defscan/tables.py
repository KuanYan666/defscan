"""Build the three analysis tables from SkillCorner dynamic events.

All coordinates are returned in the attacking team's frame on a standard
105 x 68 m pitch: x runs from 0 (attackers' own goal line) to 105 (the
defending team's goal line), y from 0 to 68.

passes   one row per pass that ends a player possession (event-only fields)
rays     one row per passing option, with SkillCorner's tracking-based
         completion probability at the passing moment (reference data)
engage   one row per on-ball engagement by a defender (tracking-based)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

L_STD, W_STD = 105.0, 68.0
STOP_WINDOW_FRAMES = 50          # 5 s at 10 fps
RESTART_STARTS = {"throw_in_reception", "corner_reception", "goal_kick_reception",
                  "free_kick_reception"}


def _std(x, y, length, width):
    """Centre-origin metres on the match pitch -> 0..105 x 0..68 standard pitch."""
    xs = np.clip(np.asarray(x, float) / length * L_STD + L_STD / 2, 0.0, L_STD)
    ys = np.clip(np.asarray(y, float) / width * W_STD + W_STD / 2, 0.0, W_STD)
    # np.clip keeps NaN; callers drop rows with missing coordinates
    return xs, ys


def _context(df, matches):
    m = matches.set_index("match_id")
    out = pd.DataFrame(index=df.index)
    out["match_id"] = df.match_id.values
    L = m.loc[df.match_id, "pitch_length"].values
    W = m.loc[df.match_id, "pitch_width"].values
    home = m.loc[df.match_id, "home_id"].values
    away = m.loc[df.match_id, "away_id"].values
    out["att_team"] = df.team_id.values
    out["def_team"] = np.where(df.team_id.values == home, away, home)
    out["phase"] = df.team_out_of_possession_phase_type.values
    out["period"] = df.period.values
    return out, L, W


def build_passes(events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Passes with start, intended target, ball end point and outcome.

    The ball end point of a successful pass is the receiver's location at
    reception. For a stopped pass it is the location where the next
    possession starts (mirrored when the other team starts it), if that
    possession starts within 5 s and not from a restart; otherwise the
    intended target. Offside passes are dropped.
    """
    pp = events[events.event_type == "player_possession"].copy()
    pp = pp.sort_values(["match_id", "frame_start"]).reset_index(drop=True)
    g = pp.groupby("match_id")
    for col in ("team_id", "start_type", "x_start", "y_start", "frame_start", "period"):
        pp["next_" + col] = g[col].shift(-1)

    ps = pp[(pp.end_type == "pass") & pp.pass_outcome.isin(["successful", "unsuccessful"])].copy()
    ps = ps[ps.player_targeted_x_pass.notna()]
    ctx, L, W = _context(ps, matches)

    sx, sy = _std(ps.x_end, ps.y_end, L, W)
    tx, ty = _std(ps.player_targeted_x_pass, ps.player_targeted_y_pass, L, W)
    stopped = (ps.pass_outcome == "unsuccessful").values

    # end point of the ball
    rx, ry = _std(ps.player_targeted_x_reception.fillna(ps.player_targeted_x_pass),
                  ps.player_targeted_y_reception.fillna(ps.player_targeted_y_pass), L, W)
    same = (ps.next_team_id == ps.team_id).values
    nx = np.where(same, ps.next_x_start, -ps.next_x_start)
    ny = np.where(same, ps.next_y_start, -ps.next_y_start)
    nxs, nys = _std(nx, ny, L, W)
    usable = ((ps.next_frame_start - ps.frame_end).values <= STOP_WINDOW_FRAMES) \
        & (ps.next_period == ps.period).values \
        & ~ps.next_start_type.isin(RESTART_STARTS).values \
        & ps.next_x_start.notna().values
    ex = np.where(stopped, np.where(usable, nxs, tx), rx)
    ey = np.where(stopped, np.where(usable, nys, ty), ry)

    out = ctx.copy()
    out["event_id"] = ps.event_id.values
    out["frame"] = ps.frame_end.values
    out["sx"], out["sy"], out["tx"], out["ty"], out["ex"], out["ey"] = sx, sy, tx, ty, ex, ey
    out["stopped"] = stopped.astype(int)
    out["stop_located"] = (stopped & usable).astype(int)
    out["high_pass"] = ps.high_pass.map({True: 1, False: 0}).values  # NaN when unknown
    out["target_xpass"] = ps.player_targeted_xpass_completion.values
    out["lead_to_shot"] = ps.lead_to_shot.astype(float).values
    out["target_len"] = np.hypot(tx - sx, ty - sy)
    out["ball_len"] = np.hypot(ex - sx, ey - sy)
    return out.reset_index(drop=True)


def build_possession_value(events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Possession start locations and whether the team possession led to a shot.

    Used to build an event-only value surface (no tracking-based value model).
    """
    pp = events[events.event_type == "player_possession"].copy()
    ctx, L, W = _context(pp, matches)
    x, y = _std(pp.x_start, pp.y_start, L, W)
    out = ctx.copy()
    out["x"], out["y"] = x, y
    out["lead_to_shot"] = pp.lead_to_shot.astype(float).values
    out = out[np.isfinite(out.x) & np.isfinite(out.y)]
    return out.reset_index(drop=True)


def build_chances(events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Per defending team and match: team possessions faced, shots conceded
    (player possessions that end in a shot) and goals conceded."""
    pp = events[events.event_type == "player_possession"]
    ctx, _, _ = _context(pp, matches)
    first = pp.first_player_possession_in_team_possession.astype(str).str.lower().eq("true").values
    df = pd.DataFrame(dict(team=ctx.def_team.values, match=ctx.match_id.values,
                           possessions=first.astype(int), shots=(pp.end_type == "shot").values.astype(int)))
    out = df.groupby(["team", "match"]).sum().reset_index()
    m = matches.set_index("match_id")
    home = m.loc[out.match, "home_id"].values == out.team.values
    out["goals"] = np.where(home, m.loc[out.match, "away_score"].values, m.loc[out.match, "home_score"].values)
    return out


def build_rays(events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Passing options as rays from the passer to the option at the passing moment.

    Positions at the passing moment (peak_passing_option_frame) are linearly
    interpolated between the option event's start and end positions of the
    passer and of the option player. For targeted options the passing moment
    is the end of the event, so no interpolation is involved.
    """
    po = events[events.event_type == "passing_option"].copy()
    po = po[po.xpass_completion.notna() & po.peak_passing_option_frame.notna()]
    ctx, L, W = _context(po, matches)
    span = (po.frame_end - po.frame_start).astype(float).values
    f = np.where(span > 0, (po.peak_passing_option_frame - po.frame_start).values / np.maximum(span, 1), 1.0)
    f = np.clip(f, 0.0, 1.0)
    lerp = lambda a, b: a.values + f * (b.values - a.values)
    sx, sy = _std(lerp(po.player_in_possession_x_start, po.player_in_possession_x_end),
                  lerp(po.player_in_possession_y_start, po.player_in_possession_y_end), L, W)
    ox, oy = _std(lerp(po.x_start, po.x_end), lerp(po.y_start, po.y_end), L, W)
    out = ctx.copy()
    out["event_id"] = po.event_id.values
    out["possession_id"] = po.associated_player_possession_event_id.values
    out["frame"] = po.peak_passing_option_frame.values
    out["sx"], out["sy"], out["ox"], out["oy"] = sx, sy, ox, oy
    out["xpass"] = po.xpass_completion.values
    out["xthreat"] = po.xthreat.values
    out["score"] = po.passing_option_score.values  # SkillCorner's option score; untargeted options are listed only above 0.6
    out["separation"] = lerp(po.separation_start, po.separation_end)
    out["targeted"] = po.targeted.astype(int).values
    out["received"] = po.received.astype(int).values
    out["at_pass_moment"] = po.passing_option_at_pass_moment.astype(int).values
    out["line_x"] = (lerp(po.last_defensive_line_x_start, po.last_defensive_line_x_end) / L) * L_STD + L_STD / 2
    out["len"] = np.hypot(ox - sx, oy - sy)
    return out.reset_index(drop=True)


def build_engagements(events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Defender on-ball engagements in the attacking team's frame.

    On-ball engagement coordinates are delivered in the defending player's
    frame, so they are mirrored into the attackers' frame. team_id is the
    defending team here.
    """
    ob = events[events.event_type == "on_ball_engagement"].copy()
    m = matches.set_index("match_id")
    L = m.loc[ob.match_id, "pitch_length"].values
    W = m.loc[ob.match_id, "pitch_width"].values
    x, y = _std(-ob.x_start.values, -ob.y_start.values, L, W)
    out = pd.DataFrame({
        "match_id": ob.match_id.values, "def_team": ob.team_id.values,
        "phase": ob.team_out_of_possession_phase_type.values,
        "subtype": ob.event_subtype.values, "x": x, "y": y,
    })
    return out
