"""Square grid on the standard pitch and exact segment-through-grid lengths."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .tables import L_STD, W_STD


class Grid:
    """Cells of side g metres; the last column and row may be narrower."""

    def __init__(self, g: float = 5.0):
        self.g = float(g)
        self.nx = int(np.ceil(L_STD / g - 1e-9))
        self.ny = int(np.ceil(W_STD / g - 1e-9))
        self.C = self.nx * self.ny
        xe = np.minimum(np.arange(self.nx + 1) * g, L_STD)
        ye = np.minimum(np.arange(self.ny + 1) * g, W_STD)
        self.x_edges, self.y_edges = xe, ye
        xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
        self.cx, self.cy = np.meshgrid(xc, yc, indexing="ij")   # (nx, ny)
        self.cx, self.cy = self.cx.ravel(), self.cy.ravel()       # cell c = i * ny + j

    def cell(self, x, y):
        i = np.clip((np.asarray(x) / self.g).astype(int), 0, self.nx - 1)
        j = np.clip((np.asarray(y) / self.g).astype(int), 0, self.ny - 1)
        return i * self.ny + j

    def neighbours(self):
        """Pairs (a, b) of edge-adjacent cells, each pair once."""
        idx = np.arange(self.C).reshape(self.nx, self.ny)
        a = np.concatenate([idx[:-1, :].ravel(), idx[:, :-1].ravel()])
        b = np.concatenate([idx[1:, :].ravel(), idx[:, 1:].ravel()])
        return a, b

    def roughness_matrix(self):
        """Graph Laplacian Q with Rough(v) = v' Q v = sum over neighbour pairs (v_a - v_b)^2."""
        a, b = self.neighbours()
        n = len(a)
        D = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)], np.r_[a, b])),
                          shape=(n, self.C))
        return (D.T @ D).tocsr()

    def segments(self, x0, y0, x1, y1, chunk: int = 200_000):
        """Sparse matrix (segments x cells) of metres each segment runs in each cell."""
        x0, y0, x1, y1 = (np.asarray(v, float) for v in (x0, y0, x1, y1))
        N = len(x0)
        rows, cols, vals = [], [], []
        xl, yl = self.x_edges[1:-1], self.y_edges[1:-1]
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            a0, b0, a1, b1 = x0[s:e], y0[s:e], x1[s:e], y1[s:e]
            dx, dy = a1 - a0, b1 - b0
            with np.errstate(divide="ignore", invalid="ignore"):
                tx = (xl[None, :] - a0[:, None]) / dx[:, None]
                ty = (yl[None, :] - b0[:, None]) / dy[:, None]
            t = np.concatenate([np.zeros((e - s, 1)), tx, ty, np.ones((e - s, 1))], axis=1)
            t = np.where(np.isfinite(t) & (t > 0) & (t < 1), t, np.nan)
            t[:, 0], t[:, -1] = 0.0, 1.0
            t.sort(axis=1)                                   # NaNs go last
            tm = (t[:, :-1] + t[:, 1:]) / 2
            dt = t[:, 1:] - t[:, :-1]
            ok = np.isfinite(dt) & (dt > 1e-12)
            r, k = np.nonzero(ok)
            mx = a0[r] + tm[r, k] * dx[r]
            my = b0[r] + tm[r, k] * dy[r]
            seglen = np.hypot(dx[r], dy[r])
            rows.append(r + s)
            cols.append(self.cell(mx, my))
            vals.append(dt[r, k] * seglen)
        rows = np.concatenate(rows) if rows else np.zeros(0, int)
        cols = np.concatenate(cols) if cols else np.zeros(0, int)
        vals = np.concatenate(vals) if vals else np.zeros(0)
        M = sp.csr_matrix((vals, (rows, cols)), shape=(N, self.C))
        M.sum_duplicates()
        M.eliminate_zeros()
        return M
