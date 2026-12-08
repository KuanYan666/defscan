"""The two scans.

Event scan (needs only pass start, intended target, ball end point, outcome):
    I  interception density, stops per metre of ball travel (Beer-Lambert hazard)
    A  avoidance density, solved from which lane attackers chose among all
       lanes within reach (conditional logit with a value term)
    D = A + I

Reference scan (needs SkillCorner's tracking-based passing options):
    mu attenuation density solved from passing-option rays whose
       transmission is the tracking-based completion probability:
       -ln xpass = alpha + sum_c lambda_c mu_c
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

from .grid import Grid


# --------------------------------------------------------------------------- I
@dataclass
class Counts:
    W: np.ndarray   # stops per cell
    L: np.ndarray   # metres of ball travel per cell


def pass_paths(grid: Grid, P, lofted: np.ndarray):
    """Per-pass sparse rows: metres of ball travel per cell (path) and the stop cell.

    Ground passes count their straight path from start to ball end point;
    lofted passes count g metres in the start cell and g in the end cell."""
    M = grid.segments(P.sx.values, P.sy.values, P.ex.values, P.ey.values)
    lof = sp.csr_matrix(
        (np.full(2 * lofted.sum(), grid.g),
         (np.r_[np.nonzero(lofted)[0], np.nonzero(lofted)[0]],
          np.r_[grid.cell(P.sx.values[lofted], P.sy.values[lofted]),
                grid.cell(P.ex.values[lofted], P.ey.values[lofted])])),
        shape=M.shape)
    keep = sp.diags((~lofted).astype(float))
    path = (keep @ M + lof).tocsr()
    st = P.stopped.values == 1
    stop = sp.csr_matrix((np.ones(st.sum()), (np.nonzero(st)[0], grid.cell(P.ex.values[st], P.ey.values[st]))),
                         shape=M.shape)
    return path, stop


def counts_from_paths(path, stop, weights=None) -> Counts:
    w = np.ones(path.shape[0]) if weights is None else np.asarray(weights, float)
    return Counts(np.asarray(stop.T @ w).ravel(), np.asarray(path.T @ w).ravel())


def interception_counts(grid: Grid, P, lofted: np.ndarray, weights=None) -> Counts:
    """W (stops) and L (metres of ball travel) per cell."""
    path, stop = pass_paths(grid, P, np.asarray(lofted, bool))
    return counts_from_paths(path, stop, weights)


def fit_interception(grid: Grid, c: Counts, sigma: float, Q=None, iters: int = 50) -> np.ndarray:
    """Maximise sum_c (W_c ln I_c - L_c I_c) - sigma Rough(ln I) by Newton's method.
    Smoothing acts on ln I, so every I_c stays positive."""
    Q = grid.roughness_matrix() if Q is None else Q
    tot = max(c.W.sum(), 1.0) / max(c.L.sum(), 1e-9)
    eta = np.full(grid.C, np.log(tot))
    for _ in range(iters):
        mu = c.L * np.exp(eta)
        grad = c.W - mu - 2 * sigma * (Q @ eta)
        H = sp.diags(mu + 1e-9) + 2 * sigma * Q
        step = spla.spsolve(H.tocsc(), grad)
        eta += step
        if np.abs(step).max() < 1e-8:
            break
    return np.exp(eta)


def interception_score(I: np.ndarray, c: Counts) -> float:
    """Held-out log-likelihood sum_c (W_c ln I_c - L_c I_c)."""
    return float(np.sum(c.W * np.log(I) - c.L * I))


# --------------------------------------------------------------------------- A
@dataclass
class ChoiceData:
    Lam: sp.csr_matrix   # lanes x cells, metres
    X: np.ndarray        # lanes x features: value of the end cell, length/10, (length/10)^2
    start: np.ndarray    # first lane of each pass
    chosen: np.ndarray   # index of the played lane of each pass
    n_lanes: int


FEATURES = ("value", "length", "length^2")


def value_surface(grid: Grid, V, bandwidth: float = 7.5) -> np.ndarray:
    """Event-only value of each cell: kernel-smoothed share of possessions
    starting nearby whose team possession led to a shot."""
    dx = grid.cx[:, None] - V.x.values[None, :]
    dy = grid.cy[:, None] - V.y.values[None, :]
    w = np.exp(-0.5 * (dx ** 2 + dy ** 2) / bandwidth ** 2)
    return (w @ V.lead_to_shot.values) / np.maximum(w.sum(axis=1), 1e-12)


def choice_data(grid: Grid, P, reach: float, value: np.ndarray) -> ChoiceData:
    """Option lanes for each ground pass: from the real start point to the centre
    of every on-pitch cell within reach, with the played lane (start to the
    intended target) replacing the lane of the target's cell. Each lane carries
    the value of its end cell and a quadratic in its length, so that the
    attackers' general preference for short passes is not read as defence."""
    sx, sy, tx, ty = P.sx.values, P.sy.values, P.tx.values, P.ty.values
    tcell = grid.cell(tx, ty)
    x0, y0, x1, y1, start, chosen = [], [], [], [], [], []
    n = 0
    for p in range(len(P)):
        d = np.hypot(grid.cx - sx[p], grid.cy - sy[p])
        cells = np.nonzero(d <= reach)[0]
        cells = cells[cells != tcell[p]]
        k = len(cells)
        start.append(n)
        chosen.append(n + k)
        x0.append(np.full(k + 1, sx[p])); y0.append(np.full(k + 1, sy[p]))
        x1.append(np.r_[grid.cx[cells], tx[p]]); y1.append(np.r_[grid.cy[cells], ty[p]])
        n += k + 1
    x0, y0, x1, y1 = (np.concatenate(v) for v in (x0, y0, x1, y1))
    Lam = grid.segments(x0, y0, x1, y1)
    length = np.hypot(x1 - x0, y1 - y0) / 10
    X = np.c_[value[grid.cell(x1, y1)], length, length ** 2]
    return ChoiceData(Lam.tocsr(), X, np.array(start), np.array(chosen), n)


def _choice_terms(theta, cd: ChoiceData):
    k = cd.X.shape[1]
    A, beta = theta[:-k], theta[-k:]
    u = cd.X @ beta - cd.Lam @ A
    m = np.maximum.reduceat(u, cd.start)
    grp = np.repeat(np.arange(len(cd.start)), np.diff(np.r_[cd.start, cd.n_lanes]))
    e = np.exp(u - m[grp])
    s = np.add.reduceat(e, cd.start)
    p = e / s[grp]
    ll = u[cd.chosen] - m - np.log(s)
    return ll, p, grp


def fit_avoidance(grid: Grid, cd: ChoiceData, sigma: float, Q=None, theta0=None):
    """Maximise sum_p ln Pr(t_p | p) - sigma Rough(A) over A and the
    preference coefficients beta (L-BFGS). Returns A, beta, the optimiser result."""
    Q = grid.roughness_matrix() if Q is None else Q
    k = cd.X.shape[1]
    y = np.zeros(cd.n_lanes); y[cd.chosen] = 1.0
    LamT = cd.Lam.T.tocsr()
    actual = LamT @ y

    def f(theta):
        ll, p, _ = _choice_terms(theta, cd)
        A = theta[:-k]
        F = ll.sum() - sigma * A @ (Q @ A)
        gA = LamT @ p - actual - 2 * sigma * (Q @ A)
        gb = cd.X[cd.chosen].sum(axis=0) - np.add.reduceat(p[:, None] * cd.X, cd.start).sum(axis=0)
        return -F, -np.r_[gA, gb]

    theta0 = np.zeros(grid.C + k) if theta0 is None else theta0
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, gtol=1e-6))
    return res.x[:-k], res.x[-k:], res


def choice_score(A, beta, cd: ChoiceData) -> float:
    ll, _, _ = _choice_terms(np.r_[A, beta], cd)
    return float(ll.sum())


# -------------------------------------------------------------------------- mu
@dataclass
class RayData:
    Lam: sp.csr_matrix   # rays x cells, metres
    y: np.ndarray        # -ln xpass


def ray_data(grid: Grid, R) -> RayData:
    Lam = grid.segments(R.sx.values, R.sy.values, R.ox.values, R.oy.values)
    return RayData(Lam.tocsr(), -np.log(np.clip(R.xpass.values, 1e-4, 1.0)))


def fit_raytrace(grid: Grid, rd: RayData, sigma: float, Q=None, weights=None):
    """Penalised (weighted) least squares:
    min sum_r w_r (y_r - alpha - Lam_r mu)^2 + sigma Rough(mu)."""
    Q = grid.roughness_matrix() if Q is None else Q
    n = rd.Lam.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    Lw = (sp.diags(w) @ rd.Lam).tocsr()
    LtL = (rd.Lam.T @ Lw).tocsr()
    Lt1 = np.asarray(Lw.sum(axis=0)).ravel()
    top = sp.hstack([sp.csr_matrix([[float(w.sum())]]), sp.csr_matrix(Lt1[None, :])])
    bot = sp.hstack([sp.csr_matrix(Lt1[:, None]), LtL + sigma * Q + 1e-8 * sp.eye(grid.C)])
    K = sp.vstack([top, bot]).tocsc()
    rhs = np.r_[(w * rd.y).sum(), Lw.T @ rd.y]
    sol = spla.spsolve(K, rhs)
    return sol[1:], sol[0]


def raytrace_sse(mu, alpha, rd: RayData) -> float:
    r = rd.y - alpha - rd.Lam @ mu
    return float(r @ r)


# --------------------------------------------------------- direction and dwell
DIRECTIONS = ("forward", "lateral", "backward")


def direction_bin(dx, dy, cuts=(45.0, 135.0)) -> np.ndarray:
    """0 forward, 1 lateral, 2 backward: the angle of travel from the attacking
    direction (x) is below 45 degrees, between 45 and 135, or above 135."""
    ang = np.degrees(np.arctan2(np.abs(np.asarray(dy, float)), np.asarray(dx, float)))
    return np.digitize(ang, cuts)


def with_dwell(Lam, cells, dwell: float):
    """Add `dwell` metres of exposure in the end cell of every lane: the reception
    is exposed to the block as if the ball travelled `dwell` metres through it."""
    if dwell == 0:
        return Lam.tocsr()
    n = Lam.shape[0]
    E = sp.csr_matrix((np.full(n, float(dwell)), (np.arange(n), np.asarray(cells))), shape=Lam.shape)
    return (Lam + E).tocsr()


def fit_grouped(grid: Grid, path, stop, groups, mask, sigma: float, Q=None, K=None, min_passes: int = 50) -> np.ndarray:
    """One interception map per group (K x cells). A group with fewer than
    `min_passes` passes in the mask takes the map of the whole mask."""
    K = int(groups.max() + 1) if K is None else K
    pooled = None
    out = np.empty((K, grid.C))
    for k in range(K):
        mk = mask & (groups == k)
        if mk.sum() >= min_passes:
            out[k] = fit_interception(grid, counts_from_paths(path, stop, mk.astype(float)), sigma, Q)
        else:
            if pooled is None:
                pooled = fit_interception(grid, counts_from_paths(path, stop, mask.astype(float)), sigma, Q)
            out[k] = pooled
    return out


def lane_grouped(Lam, maps: np.ndarray, groups) -> np.ndarray:
    """Lane integral of the group's map for every row of Lam."""
    Lam = Lam.tocsr()
    out = np.zeros(Lam.shape[0])
    for k in np.unique(groups):
        s = groups == k
        out[s] = Lam[s] @ maps[k]
    return out


# ------------------------------------------------- structure learned from passes
def cubic_features(sx, sy, ex, ey, extra=None) -> np.ndarray:
    """All monomials of degree 1 to 3 in the start and end coordinates (scaled by
    1/50), followed by any extra columns (for instance phase indicators)."""
    from itertools import combinations_with_replacement
    Z = np.c_[sx, sy, ex, ey] / 50.0
    cols = [np.prod(Z[:, list(c)], axis=1) for d in (1, 2, 3) for c in combinations_with_replacement(range(4), d)]
    X = np.column_stack(cols)
    return X if extra is None else np.c_[X, extra]


def fit_logistic(X, y, C: float = 10.0):
    """L2-penalised logistic regression, penalty ||w||^2 / (2C) on the slopes only.
    Returns (intercept, slopes)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)

    def f(t):
        z = t[0] + X @ t[1:]
        p = 1.0 / (1.0 + np.exp(-z))
        ll = np.sum(y * z - np.logaddexp(0.0, z))
        r = p - y
        g = np.r_[r.sum(), X.T @ r + t[1:] / C]
        return -ll + 0.5 * t[1:] @ t[1:] / C, g

    t0 = np.zeros(X.shape[1] + 1)
    t0[0] = np.log(max(y.mean(), 1e-3) / max(1 - y.mean(), 1e-3))
    res = minimize(f, t0, jac=True, method="L-BFGS-B", options=dict(maxiter=10000, gtol=1e-7))
    return res.x[0], res.x[1:]


def predict_logistic(coef, X) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(coef[0] + np.asarray(X, float) @ coef[1])))


def fit_linear(X, y, ridge: float = 1e-6):
    """Least squares with an intercept and a tiny ridge for numerical stability."""
    A = np.c_[np.ones(len(X)), X]
    b = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ np.asarray(y, float))
    return b


def predict_linear(b, X) -> np.ndarray:
    return b[0] + np.asarray(X, float) @ b[1:]


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))
