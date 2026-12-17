"""Plain interface: an interception map from any event data.

    import pandas as pd
    import defscan

    passes = pd.read_csv("my_passes.csv")      # columns sx, sy, ex, ey, stopped [, lofted, match_id]
    m = defscan.scan(passes)                   # interception density on a 5 m grid
    m.completion(30, 34, 60, 20)               # survival chance of a ground pass on that lane
    m.front()                                  # where the central-corridor density rises half-way

    d = defscan.directional_scan(passes)       # one map per direction of travel, with reception exposure
    d.completion(30, 34, 60, 20)               # uses the map of the lane's own direction
    defscan.team_profiles(passes)              # structure and positioning of every defence (needs def_team)

Coordinates are metres on a standard 105 x 68 m pitch in the attacking team's
frame: x runs from 0 (the attackers' own goal line) to 105 (the defending
team's goal line) and y from 0 to 68. Data given in percentages of the pitch
(as in many event feeds) can be converted with `percent_to_metres`.

One row per pass. `stopped` is 1 when the defending team ended the pass
(interception, block or tackle on the receiver) and 0 when it reached a team
mate. `ex, ey` is where the ball stopped: the receiver's location for a
completed pass, the place where the defending team won the ball for a stopped
pass (the intended end point when that is unknown). `lofted`, if present,
marks passes in the air, which count only near their two ends.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import models as M
from . import validate as VAL
from .grid import Grid
from .tables import L_STD, W_STD

REQUIRED = ("sx", "sy", "ex", "ey", "stopped")


def percent_to_metres(x, y):
    """Pitch percentages (0 to 100 on both axes) to metres on the 105 x 68 m pitch."""
    return np.asarray(x, float) * L_STD / 100.0, np.asarray(y, float) * W_STD / 100.0


def _check(passes: pd.DataFrame, required=REQUIRED) -> pd.DataFrame:
    missing = [c for c in required if c not in passes.columns]
    if missing:
        raise ValueError(f"missing columns {missing}; required are {list(required)}")
    P = passes.dropna(subset=list(required)).reset_index(drop=True)
    for c, hi in (("sx", L_STD), ("ex", L_STD), ("sy", W_STD), ("ey", W_STD)):
        v = P[c].values
        if (v < -1e-6).any() or (v > hi + 1e-6).any():
            raise ValueError(f"column {c} has values outside 0..{hi:g} m; convert to the 105 x 68 m pitch first")
    if not set(np.unique(P.stopped.values)) <= {0, 1}:
        raise ValueError("column stopped must hold 0 or 1")
    return P


def _lofted(P: pd.DataFrame) -> np.ndarray:
    if "lofted" not in P:
        return np.zeros(len(P), bool)
    return P["lofted"].astype(float).fillna(0.0).values > 0


@dataclass
class Scan:
    """An interception map: stops per metre of ball travel in every cell."""
    grid: Grid
    I: np.ndarray        # per cell, cell index = i * ny + j (i along x, j along y)
    travel: np.ndarray   # metres of ball travel per cell
    stops: np.ndarray    # stops per cell
    sigma: float

    def as_array(self) -> np.ndarray:
        """Map as an (ny, nx) array with y increasing upwards, for imshow(origin='lower')."""
        return self.I.reshape(self.grid.nx, self.grid.ny).T

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(dict(x=self.grid.cx, y=self.grid.cy, I=self.I, travel_m=self.travel, stops=self.stops))

    def supported(self, metres_per_m2: float = 2.0) -> np.ndarray:
        """Cells holding at least this much ball travel per square metre."""
        return self.travel >= metres_per_m2 * self.grid.g ** 2

    def lane_hazard(self, x0, y0, x1, y1) -> np.ndarray:
        """Integrated stopping density along straight lanes (dimensionless)."""
        x0, y0, x1, y1 = (np.atleast_1d(np.asarray(v, float)) for v in (x0, y0, x1, y1))
        return np.asarray(self.grid.segments(x0, y0, x1, y1) @ self.I).ravel()

    def completion(self, x0, y0, x1, y1) -> np.ndarray:
        """Chance that a ground pass along each lane is not stopped (Beer-Lambert law)."""
        return np.exp(-self.lane_hazard(x0, y0, x1, y1))

    def front(self, frac: float = 0.5, metres_per_m2: float = 2.0) -> float:
        """x where the central-corridor profile (y 15 to 55 m) first rises `frac` of
        the way from its minimum to its maximum, over supported columns only."""
        cols = VAL.supported_columns(self.supported(metres_per_m2), grid=self.grid)
        if not cols.any():
            raise ValueError("no supported columns; use more passes or a lower metres_per_m2")
        return VAL.front(self.I, self.grid, frac, columns=cols)


def scan(passes: pd.DataFrame, grid_size: float = 5.0, sigma: float = 3.0) -> Scan:
    """Interception density from passes alone (penalised maximum likelihood with
    a roughness penalty on ln I, strength `sigma`)."""
    P = _check(passes)
    g = Grid(grid_size)
    lofted = _lofted(P)
    c = M.interception_counts(g, P, lofted)
    return Scan(g, M.fit_interception(g, c, sigma), c.L, c.W, float(sigma))


def choose_sigma(passes: pd.DataFrame, groups: str = "match_id", candidates=(0.3, 1, 3, 10, 30, 100),
                 grid_size: float = 5.0, folds: int = 4, seed: int = 0):
    """Smoothing strength by cross-validation over groups (normally matches):
    each fold is scored by the held-out log-likelihood of its stops. Returns the
    best value and the score of every candidate."""
    P = _check(passes, REQUIRED + (groups,))
    g = Grid(grid_size)
    Q = g.roughness_matrix()
    lofted = _lofted(P)
    path, stop = M.pass_paths(g, P, lofted)
    ids = np.unique(P[groups].values)
    if len(ids) < folds:
        raise ValueError(f"need at least {folds} distinct values in column {groups}")
    parts = np.array_split(np.random.default_rng(seed).permutation(ids), folds)
    scores = {}
    for s in candidates:
        tot = 0.0
        for f in parts:
            te = P[groups].isin(f).values
            I = M.fit_interception(g, M.counts_from_paths(path, stop, (~te).astype(float)), s, Q)
            tot += M.interception_score(I, M.counts_from_paths(path, stop, te.astype(float)))
        scores[s] = tot
    return max(scores, key=scores.get), scores


def reference_scan(options: pd.DataFrame, grid_size: float = 5.0, sigma: float = 300.0):
    """Attenuation density from passing options with a completion probability
    (columns sx, sy, ox, oy, xpass): -ln xpass = alpha + sum over cells of
    metres x mu. Returns a Scan holding mu (stops per metre, same units as I)
    and the fitted intercept alpha."""
    R = _check(options.rename(columns={"ox": "ex", "oy": "ey"}).assign(stopped=0))
    if "xpass" not in R:
        raise ValueError("missing column xpass")
    g = Grid(grid_size)
    rd = M.ray_data(g, R.rename(columns={"ex": "ox", "ey": "oy"}))
    mu, alpha = M.fit_raytrace(g, rd, sigma)
    travel = np.asarray(rd.Lam.sum(axis=0)).ravel()
    return Scan(g, mu, travel, np.zeros(g.C), float(sigma)), float(alpha)


# ------------------------------------------------------ direction-aware map
@dataclass
class DirectionalScan:
    """One interception map per direction of travel (forward, lateral, backward,
    relative to the attacking direction), each with `dwell` metres of reception
    exposure added in the end cell of every lane."""
    scans: dict          # direction name -> Scan
    dwell: float

    def lane_hazard(self, x0, y0, x1, y1) -> np.ndarray:
        x0, y0, x1, y1 = (np.atleast_1d(np.asarray(v, float)) for v in (x0, y0, x1, y1))
        g = next(iter(self.scans.values())).grid
        Lam = M.with_dwell(g.segments(x0, y0, x1, y1), g.cell(x1, y1), self.dwell)
        maps = np.array([self.scans[d].I for d in M.DIRECTIONS])
        return M.lane_grouped(Lam, maps, M.direction_bin(x1 - x0, y1 - y0))

    def completion(self, x0, y0, x1, y1) -> np.ndarray:
        """Chance that a pass along each lane is not stopped."""
        return np.exp(-self.lane_hazard(x0, y0, x1, y1))


def _groups(P, by_phase):
    d = M.direction_bin(P.ex.values - P.sx.values, P.ey.values - P.sy.values)
    tx = P["tx"].values if "tx" in P else P.ex.values
    ty = P["ty"].values if "ty" in P else P.ey.values
    dt = M.direction_bin(tx - P.sx.values, ty - P.sy.values)
    if not by_phase:
        return d, dt, 3, tx, ty
    ph = pd.factorize(P["phase"])[0]
    return ph * 3 + d, ph * 3 + dt, 3 * (ph.max() + 1), tx, ty


def directional_scan(passes: pd.DataFrame, grid_size: float = 5.0, sigma: float = 0.3, dwell: float = 10.0) -> DirectionalScan:
    """Direction-aware interception map. The defaults are the values chosen by
    cross-validation on the A-League open data (sigma 0.3, 10 m of reception exposure)."""
    P = _check(passes)
    g = Grid(grid_size)
    Q = g.roughness_matrix()
    path, stop = M.pass_paths(g, P, _lofted(P))
    path = M.with_dwell(path, g.cell(P.ex.values, P.ey.values), dwell)
    d = M.direction_bin(P.ex.values - P.sx.values, P.ey.values - P.sy.values)
    maps = M.fit_grouped(g, path, stop, d, np.ones(len(P), bool), sigma, Q, K=3)
    scans = {}
    for k, name in enumerate(M.DIRECTIONS):
        w = (d == k).astype(float)
        c = M.counts_from_paths(path, stop, w)
        scans[name] = Scan(g, maps[k], c.L, c.W, float(sigma))
    return DirectionalScan(scans, float(dwell))


def team_profiles(passes: pd.DataFrame, team: str = "def_team", grid_size: float = 5.0, sigma: float = 0.3,
                  dwell: float = 10.0, by_phase: bool = False) -> pd.DataFrame:
    """Split every defence into two parts, from passes alone.

    structure:   mean stop probability of the passes it faced, from a
                 direction-aware map fitted on the other teams' passes, minus
                 the league mean (how risky the passes it makes opponents play are);
    positioning: its stop rate minus that expected rate (how many more of those
                 passes it stops than the league would).

    Optional columns: tx, ty (intended end point; ex, ey are used otherwise) and,
    with by_phase=True, phase (one map per phase and direction)."""
    P = _check(passes, REQUIRED + (team,) + (("phase",) if by_phase else ()))
    g = Grid(grid_size)
    Q = g.roughness_matrix()
    path, stop = M.pass_paths(g, P, _lofted(P))
    path = M.with_dwell(path, g.cell(P.ex.values, P.ey.values), dwell)
    gP, gT, K, tx, ty = _groups(P, by_phase)
    lane = M.with_dwell(g.segments(P.sx.values, P.sy.values, tx, ty), g.cell(tx, ty), dwell)
    expected = np.full(len(P), np.nan)
    teams = P[team].values
    for t in pd.unique(teams):
        tr, te = teams != t, teams == t
        maps = M.fit_grouped(g, path, stop, gP, tr, sigma, Q, K=K)
        expected[te] = 1 - np.exp(-M.lane_grouped(lane[te], maps, gT[te]))
    D = pd.DataFrame({team: teams, "stopped": P.stopped.values, "expected": expected})
    out = D.groupby(team).agg(passes=("stopped", "size"), stop_rate=("stopped", "mean"), expected=("expected", "mean"))
    out["structure"] = out.expected - D.expected.mean()
    out["positioning"] = out.stop_rate - out.expected
    return out.sort_values("positioning", ascending=False)


# ------------------------------------------------------------ structure model
@dataclass
class StructureModel:
    """The part of a pass's risk that is fixed before it is played: an L2-penalised
    logistic regression on every term up to degree 3 in the start and target
    coordinates, plus one indicator per block (or phase) when a phase column is
    given. Fitted to pass outcomes, this is the "structure from passes" model of
    the entry (AUC 0.844 on held-out A-League matches)."""
    intercept: float
    slopes: np.ndarray
    phases: tuple
    phase_column: str | None

    def _X(self, passes: pd.DataFrame) -> np.ndarray:
        P = passes
        tx = P["tx"].values if "tx" in P else P["ex"].values
        ty = P["ty"].values if "ty" in P else P["ey"].values
        extra = None
        if self.phase_column is not None:
            ph = P[self.phase_column].values
            extra = np.c_[tuple((ph == v).astype(float) for v in self.phases)]
        return M.cubic_features(P["sx"].values, P["sy"].values, tx, ty, extra)

    def predict(self, passes: pd.DataFrame) -> np.ndarray:
        """Probability that each pass is stopped."""
        return M.predict_logistic((self.intercept, self.slopes), self._X(passes))


def structure_model(passes: pd.DataFrame, phase: str | None = None, C: float = 10.0) -> StructureModel:
    """Fit the structure model to pass outcomes. Uses the intended end point (tx, ty)
    when given, as in the entry; otherwise the ball's end point (ex, ey), which
    for a stopped pass is where it was stopped and so makes the fit optimistic.
    `phase` names an optional column of block or phase labels (one indicator per
    label). C is the inverse penalty strength; 10 was chosen by cross-validation."""
    P = _check(passes, REQUIRED + ((phase,) if phase else ()))
    phases = tuple(pd.unique(P[phase])) if phase else ()
    m = StructureModel(0.0, np.zeros(0), phases, phase)
    b0, b = M.fit_logistic(m._X(P), P.stopped.values, C)
    return StructureModel(float(b0), b, phases, phase)
