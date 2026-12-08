"""Comparison of the event scan with SkillCorner's tracking-based measures."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

from .grid import Grid


def corridor_columns(grid: Grid, y_lo: float = 15.0, y_hi: float = 55.0) -> np.ndarray:
    """Boolean mask over the y-cells of the central corridor."""
    yc = (grid.y_edges[:-1] + grid.y_edges[1:]) / 2
    return (yc >= y_lo) & (yc <= y_hi)


def supported_columns(*cell_ok: np.ndarray, grid: Grid, share: float = 0.75) -> np.ndarray:
    """x-columns in which at least `share` of corridor cells are supported in every map."""
    ok = np.logical_and.reduce([c.reshape(grid.nx, grid.ny) for c in cell_ok])
    return ok[:, corridor_columns(grid)].mean(axis=1) >= share


def front(v: np.ndarray, grid: Grid, frac: float = 0.5, columns: np.ndarray | None = None,
          y_lo: float = 15.0, y_hi: float = 55.0) -> float:
    """x (m from the attackers' goal line) where the central-corridor profile of a
    map first reaches `frac` of the way from its minimum to its maximum,
    interpolated linearly between cell centres. Only the x-columns flagged in
    `columns` enter the profile, so that unsupported, extrapolated cells cannot
    move the front."""
    V = v.reshape(grid.nx, grid.ny)
    prof = V[:, corridor_columns(grid, y_lo, y_hi)].mean(axis=1)
    xc = (grid.x_edges[:-1] + grid.x_edges[1:]) / 2
    if columns is not None:
        prof, xc = prof[columns], xc[columns]
    lo, hi = prof.min(), prof.max()
    thr = lo + frac * (hi - lo)
    i = int(np.argmax(prof >= thr))
    if i == 0:
        return float(xc[0])
    return float(xc[i - 1] + (thr - prof[i - 1]) / (prof[i] - prof[i - 1]) * (xc[i] - xc[i - 1]))


def partial_spearman(a, b, c) -> float:
    """Rank correlation of a and b after removing a quadratic in the rank of c from both."""
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    X = np.c_[np.ones_like(rc), rc, rc ** 2]
    ea = ra - X @ np.linalg.lstsq(X, ra, rcond=None)[0]
    eb = rb - X @ np.linalg.lstsq(X, rb, rcond=None)[0]
    return float(np.corrcoef(ea, eb)[0, 1])


def auc(score, label) -> float:
    """Area under the ROC curve (probability a positive outranks a negative)."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    r = rankdata(score)
    n1 = label.sum()
    n0 = len(label) - n1
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def log_loss(p, label) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(label, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def lane_metrics(pred, y, length) -> dict:
    return dict(spearman=float(spearmanr(pred, y)[0]), partial_len=partial_spearman(pred, y, length))


def match_bootstrap(match_ids, stat_fn, B: int = 200, seed: int = 0):
    """Percentile interval of stat_fn(weights) where weights count how often each
    match is drawn; stat_fn receives a dict match_id -> multiplicity."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(sorted(set(match_ids)))
    out = []
    for _ in range(B):
        draw = rng.choice(ids, len(ids), replace=True)
        u, k = np.unique(draw, return_counts=True)
        out.append(stat_fn(dict(zip(u, k))))
    return np.asarray(out)
