"""End-to-end analysis of the entry: tables, settings chosen by cross-validation,
the cross-fitted validation ladder, the direction effect, the learning curve, the
team decomposition, and both figures.

Evaluation uses the three block phases only (high, medium and low block). The other
SkillCorner phase labels are partly defined by what happens to the ball (the stop
rate is 0.52 in 'chaotic' and 0.67 in 'disruption'), so a model given those labels
would be scored on information about the outcome."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr

from . import data, models as M, tables, validate as VAL
from .grid import Grid

BLOCKS = ["high_block", "medium_block", "low_block"]
SIGMA_ORIGINAL = [0.3, 1, 3, 10, 30, 100]   # isotropic map of version 0.2 (stop likelihood)
SIGMA_MAP = [0.1, 0.3, 1, 3]                # direction-aware map (outcome likelihood)
DWELLS = [0, 10, 20, 40, 80]                # metres of reception exposure in the end cell
SIGMA_MU = [100, 300, 1000, 3000]           # reference map fitted to tracking xpass
LOGISTIC_C = [1, 3, 10, 30]                 # structure model learned from pass outcomes
SIGMA_A_GRID = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)   # defensive density (paper model)
CROSSFIT_SEED = 7
KINDS = {"original": 1, "phase": 4, "direction": 3, "phase_direction": 12}


def _log(msg, t0):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def _bernoulli(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class Study:
    """Tables, lane geometry, groupings and the match splits of one grid size."""

    def __init__(self, data_dir, grid_size=5.0, seed=2026, n_test=4, stop_rule="next_possession"):
        ev, ms = data.load(data_dir)
        self.matches = ms
        P = tables.build_passes(ev, ms)
        if stop_rule == "drop_unlocated":  # robustness: keep only stops located by the next possession
            P = P[(P.stopped == 0) | (P.stop_located == 1)].reset_index(drop=True)
        self.P = P
        self.R = R = tables.build_rays(ev, ms)
        self.V = tables.build_possession_value(ev, ms)
        self.C = tables.build_chances(ev, ms)
        self.g = g = Grid(grid_size)
        self.Q = g.roughness_matrix()
        self.reach = float(np.percentile(P.target_len[P.high_pass == 0], 99))
        self.lofted = ((P.high_pass == 1) | (P.high_pass.isna() & (P.target_len > self.reach))).values
        self.ground = (((P.high_pass == 0) | P.high_pass.isna()) & (P.target_len <= self.reach)).values
        path, self.stop = M.pass_paths(g, P, self.lofted)
        self.path0 = path.tocsr()
        self.lane0 = g.segments(P.sx, P.sy, P.tx, P.ty).tocsr()
        self.ray0 = g.segments(R.sx, R.sy, R.ox, R.oy).tocsr()
        self.end_path = g.cell(P.ex.values, P.ey.values)
        self.end_lane = g.cell(P.tx.values, P.ty.values)
        self.end_ray = g.cell(R.ox.values, R.oy.values)
        self.ray_y = -np.log(np.clip(R.xpass.values, 1e-4, 1.0))
        self.y = P.stopped.values.astype(float)
        self.has_x = P.target_xpass.notna().values
        self.yx = -M.logit(P.target_xpass.values)          # logit of the tracking-based failure probability
        self.phP = np.select([P.phase.values == b for b in BLOCKS], [1, 2, 3], 0)
        self.phR = np.select([R.phase.values == b for b in BLOCKS], [1, 2, 3], 0)
        self.blkP, self.blkR = self.phP > 0, self.phR > 0
        self.dirP = M.direction_bin(P.ex.values - P.sx.values, P.ey.values - P.sy.values)
        self.dirT = M.direction_bin(P.tx.values - P.sx.values, P.ty.values - P.sy.values)
        self.dirR = M.direction_bin(R.ox.values - R.sx.values, R.oy.values - R.sy.values)
        dumP = np.c_[tuple((self.phP == k).astype(float) for k in (1, 2, 3))]
        dumR = np.c_[tuple((self.phR == k).astype(float) for k in (1, 2, 3))]
        self.XP = M.cubic_features(P.sx.values, P.sy.values, P.tx.values, P.ty.values, dumP)
        self.XR = M.cubic_features(R.sx.values, R.sy.values, R.ox.values, R.oy.values, dumR)
        self.n_cubic = self.XP.shape[1] - 3
        self.mid, self.rmid = P.match_id.values, R.match_id.values
        mids = np.array(sorted(P.match_id.unique()))
        rng = np.random.default_rng(seed)
        self.test = np.sort(rng.choice(mids, n_test, replace=False))
        self.train = np.setdiff1d(mids, self.test)
        self.folds = [np.sort(f) for f in np.array_split(rng.permutation(self.train), 4)]
        self.all_matches = mids
        self.xfolds = [np.sort(f) for f in np.array_split(np.random.default_rng(CROSSFIT_SEED).permutation(mids), 5)]
        self.set_dwell(0)

    # -- geometry --------------------------------------------------------------
    def set_dwell(self, d):
        """Exposure of the reception: d metres added in the end cell of every path,
        intended lane and option ray."""
        self.dwell = d
        self.path = M.with_dwell(self.path0, self.end_path, d)
        self.lane = M.with_dwell(self.lane0, self.end_lane, d)
        self.ray = M.with_dwell(self.ray0, self.end_ray, d)

    def pmask(self, matches):
        return np.isin(self.mid, matches)

    def rmask(self, matches):
        return np.isin(self.rmid, matches)

    def groups(self, kind):
        """(groups of fitted paths, of intended lanes, of option rays, passes used)."""
        n, r = len(self.P), len(self.R)
        if kind == "original":
            return np.zeros(n, int), np.zeros(n, int), np.zeros(r, int), np.ones(n, bool)
        if kind == "phase":
            return self.phP, self.phP, self.phR, self.blkP
        if kind == "direction":
            return self.dirP, self.dirT, self.dirR, np.ones(n, bool)
        if kind == "phase_direction":
            return self.phP * 3 + self.dirP, self.phP * 3 + self.dirT, self.phR * 3 + self.dirR, self.blkP
        raise ValueError(kind)

    # -- event maps ------------------------------------------------------------
    def fit_I(self, mask, sigma):
        return M.fit_interception(self.g, M.counts_from_paths(self.path, self.stop, mask.astype(float)), sigma, self.Q)

    def fit_map(self, mask, kind, sigma):
        gP, _, _, base = self.groups(kind)
        return M.fit_grouped(self.g, self.path, self.stop, gP, mask & base, sigma, self.Q, K=KINDS[kind])

    def lane_risk(self, maps, kind, rows, on="pass"):
        _, gT, gR, _ = self.groups(kind)
        if on == "pass":
            return M.lane_grouped(self.lane[rows], maps, gT[rows])
        return M.lane_grouped(self.ray[rows], maps, gR[rows])

    # -- reference map fitted to tracking xpass ---------------------------------
    def fit_reference(self, rmask, kind, sigma, min_rays=100):
        _, _, gR, _ = self.groups(kind)
        K = KINDS[kind]
        mus, alphas = np.zeros((K, self.g.C)), np.zeros(K)
        for k in range(K):
            mk = rmask & (gR == k)
            mk = mk if mk.sum() >= min_rays else rmask
            mus[k], alphas[k] = M.fit_raytrace(self.g, M.RayData(self.ray[mk], self.ray_y[mk]), sigma, self.Q)
        return mus, alphas

    def ref_risk(self, ref, kind, rows, on="pass"):
        mus, alphas = ref
        _, gT, gR, _ = self.groups(kind)
        g = gT[rows] if on == "pass" else gR[rows]
        Lam = self.lane[rows] if on == "pass" else self.ray[rows]
        return M.lane_grouped(Lam, mus, g) + alphas[g]

    # -- avoidance (negative check) ---------------------------------------------
    def value(self, matches):
        v = M.value_surface(self.g, self.V[self.V.match_id.isin(matches)])
        return v / v.max()

    def choice(self, mask, value):
        return M.choice_data(self.g, self.P[mask & self.ground].reset_index(drop=True), self.reach, value)


# ---------------------------------------------------------------------------
def _best(cv, higher=True):
    k = max(cv, key=cv.get) if higher else min(cv, key=cv.get)
    return k


def choose_settings(S: Study, t0):
    """Every setting is chosen on the 16 training matches (four folds), with event
    data only, except the reference map, which is a tracking-based benchmark."""
    cv = {"sigma_original": {}, "map": {}, "logistic_C": {}, "sigma_reference": {}}
    S.set_dwell(0)
    for s in SIGMA_ORIGINAL:
        sc = 0.0
        for f in S.folds:
            I = S.fit_I(S.pmask(np.setdiff1d(S.train, f)), s)
            sc += M.interception_score(I, M.counts_from_paths(S.path, S.stop, S.pmask(f).astype(float)))
        cv["sigma_original"][s] = sc
    for d in DWELLS:
        S.set_dwell(d)
        for s in SIGMA_MAP:
            ll = 0.0
            for f in S.folds:
                maps = S.fit_map(S.pmask(np.setdiff1d(S.train, f)), "phase_direction", s)
                te = S.pmask(f) & S.blkP
                ll += _bernoulli(1 - np.exp(-S.lane_risk(maps, "phase_direction", te)), S.y[te])
            cv["map"][(d, s)] = ll
    _log(f"map: outcome log-likelihood by (dwell, sigma) {cv['map']}", t0)
    dwell, sigma = _best(cv["map"])
    sel = S.blkP & S.has_x
    for c in LOGISTIC_C:
        ll = 0.0
        for f in S.folds:
            tr = sel & S.pmask(np.setdiff1d(S.train, f))
            te = sel & S.pmask(f)
            ll += _bernoulli(M.predict_logistic(M.fit_logistic(S.XP[tr], S.y[tr], c), S.XP[te]), S.y[te])
        cv["logistic_C"][c] = ll
    S.set_dwell(dwell)
    for s in SIGMA_MU:
        sse = 0.0
        for f in S.folds:
            ref = S.fit_reference(S.rmask(np.setdiff1d(S.train, f)) & S.blkR, "phase_direction", s)
            te = S.rmask(f) & S.blkR
            sse += float(((S.ray_y[te] - S.ref_risk(ref, "phase_direction", te, "ray")) ** 2).sum())
        cv["sigma_reference"][s] = -sse
    st = dict(sigma_original=_best(cv["sigma_original"]), dwell=dwell, sigma_map=sigma,
              logistic_C=_best(cv["logistic_C"]), sigma_reference=_best(cv["sigma_reference"]))
    for key, lst in (("sigma_original", SIGMA_ORIGINAL), ("sigma_map", SIGMA_MAP), ("dwell", DWELLS),
                     ("logistic_C", LOGISTIC_C), ("sigma_reference", SIGMA_MU)):
        if st[key] in (lst[0], lst[-1]):
            print(f"note: {key} = {st[key]} lies at the end of its candidate list")
    return st, cv


# ---------------------------------------------------------------------------
LADDER = ["length", "original", "phase", "direction", "isotropic", "map", "reference", "passes", "tracking", "xpass"]
LADDER_LABEL = {"length": "Pass length", "original": "Earlier single map", "phase": "Earlier map by block",
                "direction": "Map by direction, no phase", "isotropic": "Map by phase, same dwell",
                "map": "Maps by block and direction", "reference": "Same map fitted to tracking",
                "passes": "Structure from pass outcomes", "tracking": "Structure from tracking xpass",
                "xpass": "SkillCorner xpass"}


def crossfit_ladder(S: Study, st, B, t0, seed=5):
    """Every match predicted by models fitted on the other matches (five folds over
    all 20 matches). Scored on block-phase passes that carry a tracking-based
    completion probability (AUC, log-loss) and on block-phase passing options
    (partial Spearman with -ln xpass, controlling for option length)."""
    selP, selR = S.blkP & S.has_x, S.blkR
    sP = {k: np.full(len(S.P), np.nan) for k in LADDER}
    sR = {k: np.full(len(S.R), np.nan) for k in LADDER}
    prob = {k: np.full(len(S.P), np.nan) for k in LADDER}
    d, s = st["dwell"], st["sigma_map"]
    for f in S.xfolds:
        rest = S.pmask(np.setdiff1d(S.all_matches, f))
        rrest = S.rmask(np.setdiff1d(S.all_matches, f))
        te, rte = S.pmask(f) & selP, S.rmask(f) & selR
        for kind, name, dw, sig in (("original", "original", 0, st["sigma_original"]), ("phase", "phase", 0, st["sigma_original"]),
                                    ("direction", "direction", d, s), ("phase", "isotropic", d, s),
                                    ("phase_direction", "map", d, s)):
            S.set_dwell(dw)
            maps = S.fit_map(rest, kind, sig)
            sP[name][te] = S.lane_risk(maps, kind, te)
            sR[name][rte] = S.lane_risk(maps, kind, rte, "ray")
            prob[name][te] = 1 - np.exp(-sP[name][te])
        S.set_dwell(d)
        ref = S.fit_reference(rrest & S.blkR, "phase_direction", st["sigma_reference"])
        sP["reference"][te] = S.ref_risk(ref, "phase_direction", te)
        sR["reference"][rte] = S.ref_risk(ref, "phase_direction", rte, "ray")
        prob["reference"][te] = 1 - np.exp(-np.maximum(sP["reference"][te], 0))
        tr = rest & selP
        coef = M.fit_logistic(S.XP[tr], S.y[tr], st["logistic_C"])
        sP["passes"][te] = prob["passes"][te] = M.predict_logistic(coef, S.XP[te])
        sR["passes"][rte] = M.predict_logistic(coef, S.XR[rte])
        b = M.fit_linear(S.XP[tr], S.yx[tr])
        sP["tracking"][te] = M.predict_linear(b, S.XP[te])
        sR["tracking"][rte] = M.predict_linear(b, S.XR[rte])
        prob["tracking"][te] = _sigmoid(sP["tracking"][te])
    sP["length"], sR["length"] = S.P.target_len.values.astype(float), S.R.len.values.astype(float)
    sP["xpass"] = -S.P.target_xpass.values
    prob["xpass"] = 1 - S.P.target_xpass.values
    y, yr, Lr = S.y, S.ray_y, S.R.len.values
    res = {}
    for k in LADDER:
        r = dict(label=LADDER_LABEL[k], auc=VAL.auc(sP[k][selP], y[selP]))
        if np.isfinite(prob[k][selP]).all():
            r["log_loss"] = VAL.log_loss(prob[k][selP], y[selP])
        if k not in ("length", "xpass"):
            r["option_ps"] = VAL.partial_spearman(sR[k][selR], yr[selR], Lr[selR])
        res[k] = r
    lo, hi = res["length"]["auc"], res["xpass"]["auc"]
    for k in LADDER:
        res[k]["share_of_xpass_lift"] = (res[k]["auc"] - lo) / (hi - lo)
    res["constant"] = dict(log_loss=VAL.log_loss(np.full(selP.sum(), y[selP].mean()), y[selP]))
    _log("cross-fitted ladder done; bootstrapping differences", t0)
    # match-bootstrap intervals for the differences that carry the argument
    pairs_auc = [("passes", "tracking"), ("map", "reference"), ("map", "original"), ("map", "phase"),
                 ("map", "isotropic"), ("xpass", "tracking"), ("passes", "length")]
    pairs_ps = [("map", "reference"), ("map", "original"), ("map", "isotropic"), ("passes", "tracking")]
    idxP = {m: np.nonzero(selP & (S.mid == m))[0] for m in S.all_matches}
    idxR = {m: np.nonzero(selR & (S.rmid == m))[0] for m in S.all_matches}
    rng = np.random.default_rng(seed)
    da, dp = [], []
    for _ in range(B):
        draw = rng.choice(S.all_matches, len(S.all_matches))
        ip = np.concatenate([idxP[m] for m in draw])
        ir = np.concatenate([idxR[m] for m in draw])
        a = {k: VAL.auc(sP[k][ip], y[ip]) for k in {x for p in pairs_auc for x in p}}
        da.append([a[i] - a[j] for i, j in pairs_auc])
        if len(dp) < max(50, B // 4):
            p = {k: VAL.partial_spearman(sR[k][ir], yr[ir], Lr[ir]) for k in {x for q in pairs_ps for x in q}}
            dp.append([p[i] - p[j] for i, j in pairs_ps])
    da, dp = np.array(da), np.array(dp)
    res["differences_auc"] = {f"{i}-{j}": dict(point=res[i]["auc"] - res[j]["auc"], ci90=np.percentile(da[:, n], [5, 95]).tolist())
                              for n, (i, j) in enumerate(pairs_auc)}
    res["differences_option_ps"] = {f"{i}-{j}": dict(point=res[i]["option_ps"] - res[j]["option_ps"],
                                                     ci90=np.percentile(dp[:, n], [5, 95]).tolist())
                                    for n, (i, j) in enumerate(pairs_ps)}
    res["n_passes"], res["n_options"] = int(selP.sum()), int(selR.sum())
    _log("bootstrap done", t0)
    return res, sP, sR


def adds_to_xpass(S: Study, sP):
    """Does the event map add anything once xpass is known? Logistic recalibration
    of xpass with and without the map's lane risk, cross-fitted on the same folds."""
    selP = S.blkP & S.has_x
    feats = {"xpass": np.c_[S.yx], "xpass + map": np.c_[S.yx, np.log(np.maximum(sP["map"], 1e-6))]}
    out = {}
    for name, X in feats.items():
        p = np.full(len(S.P), np.nan)
        for f in S.xfolds:
            tr, te = selP & ~S.pmask(f), selP & S.pmask(f)
            p[te] = M.predict_logistic(M.fit_logistic(X[tr], S.y[tr], 100.0), X[te])
        out[name] = dict(auc=VAL.auc(p[selP], S.y[selP]), log_loss=VAL.log_loss(p[selP], S.y[selP]))
    return out


def anisotropy(S: Study, sR, B, lo=8.0, hi=20.0, seed=9):
    """Risk per metre of forward against lateral and backward options of similar
    length (8 to 20 m) that start in the same cell, on cross-fitted predictions of
    all 20 matches: tracking (-ln xpass), the direction-aware map and the map by
    phase alone fitted with the same dwell and smoothing."""
    sel = S.blkR & (S.R.len.values >= lo) & (S.R.len.values <= hi)
    L = S.R.len.values[sel]
    D = pd.DataFrame(dict(match=S.rmid[sel], ph=S.phR[sel], dr=S.dirR[sel],
                          sc=S.g.cell(S.R.sx.values[sel], S.R.sy.values[sel]),
                          tracking=S.ray_y[sel] / L, map=sR["map"][sel] / L, isotropic=sR["isotropic"][sel] / L))

    def ratios(d):
        o = {}
        for ph in (1, 2, 3):
            g = d[d.ph == ph]
            for col in ("tracking", "map", "isotropic"):
                m = g.groupby(["sc", "dr"])[col].mean().unstack()
                for b, nm in ((1, "lateral"), (2, "backward")):
                    if 0 in m and b in m:
                        mm = m[[0, b]].dropna()
                        o[(ph, col, nm)] = float(np.exp(np.mean(np.log(mm[0] / mm[b])))) if len(mm) > 3 else np.nan
                    else:
                        o[(ph, col, nm)] = np.nan
        return o

    point = ratios(D)
    rng = np.random.default_rng(seed)
    by = {m: g for m, g in D.groupby("match")}
    boots = [ratios(pd.concat([by[m] for m in rng.choice(S.all_matches, len(S.all_matches))])) for _ in range(max(50, B // 2))]
    out = {}
    for ph, nm in ((1, "high_block"), (2, "medium_block"), (3, "low_block")):
        g = D[D.ph == ph]
        o = dict(n_options=int(len(g)), share_forward=float((g.dr == 0).mean()))
        for col in ("tracking", "map", "isotropic"):
            for b in ("lateral", "backward"):
                key = (ph, col, b)
                arr = np.array([x[key] for x in boots])
                o[f"{col}_forward_over_{b}"] = point[key]
                o[f"{col}_forward_over_{b}_ci90"] = np.nanpercentile(arr, [5, 95]).tolist()
        out[nm] = o
    return out


def phase_labels(S: Study):
    """Stop rate by SkillCorner phase: the reason evaluation keeps to the blocks."""
    g = S.P.groupby("phase").stopped.agg(["size", "mean"])
    return {k: dict(passes=int(v["size"]), stop_rate=float(v["mean"])) for k, v in g.iterrows()}


def learning_curve(S: Study, st, t0, ks=(1, 2, 4, 8, 16), draws=8, seed=11):
    """AUC on the block passes of the four held-out matches when each model is
    learned from k randomly drawn training matches."""
    rng = np.random.default_rng(seed)
    S.set_dwell(st["dwell"])
    selP = S.blkP & S.has_x
    te = S.pmask(S.test) & selP
    rows = []
    for k in ks:
        for d in range(1 if k >= len(S.train) else draws):
            ms = np.sort(rng.choice(S.train, k, replace=False))
            tr = S.pmask(ms) & selP
            r = dict(k=int(k), draw=d, n_pass=int(tr.sum()))
            r["passes"] = VAL.auc(M.predict_logistic(M.fit_logistic(S.XP[tr], S.y[tr], st["logistic_C"]), S.XP[te]), S.y[te])
            r["tracking"] = VAL.auc(M.predict_linear(M.fit_linear(S.XP[tr], S.yx[tr]), S.XP[te]), S.y[te])
            maps = S.fit_map(S.pmask(ms), "phase_direction", st["sigma_map"])
            r["map"] = VAL.auc(S.lane_risk(maps, "phase_direction", te), S.y[te])
            rows.append(r)
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(S.out, "learning_curve.csv"), index=False)
    summ = {name: {str(k): dict(mean=float(g[name].mean()), min=float(g[name].min()), max=float(g[name].max()))
                   for k, g in C.groupby("k")} for name in ("passes", "tracking", "map")}
    summ["passes_per_match"] = float(C.n_pass.mean() / C.k.mean()) if len(C) else float("nan")
    summ["xpass_on_test"] = VAL.auc(-S.P.target_xpass.values[te], S.y[te])
    _log("learning curve done", t0)
    return summ


# ---------------------------------------------------------------------------
def _team_parts(S: Study, st, sel, structure="map", phase=True):
    """Leave-team-out league structure for every defence: the expected stop
    probability of each pass it faced, from a model fitted on the other teams'
    passes, and the tracking analogue (logit of 1 - xpass regressed on the same
    geometry). Returns one row per pass in sel."""
    X = S.XP if phase else S.XP[:, :S.n_cubic]
    kind = "phase_direction" if phase else "direction"
    pe, px = np.full(len(S.P), np.nan), np.full(len(S.P), np.nan)
    for t in np.unique(S.P.def_team.values[sel]):
        tr, te = sel & (S.P.def_team.values != t), sel & (S.P.def_team.values == t)
        if structure == "map":
            maps = S.fit_map(tr, kind, st["sigma_map"])
            pe[te] = 1 - np.exp(-S.lane_risk(maps, kind, te))
        else:
            pe[te] = M.predict_logistic(M.fit_logistic(X[tr], S.y[tr], st["logistic_C"]), X[te])
        px[te] = M.predict_linear(M.fit_linear(X[tr], S.yx[tr]), X[te])
    return pd.DataFrame(dict(team=S.P.def_team.values, att=S.P.att_team.values, match=S.mid,
                             y=S.y, pe=pe, yx=S.yx, px=px))[sel].reset_index(drop=True)


def _team_table(D):
    a = D.groupby("team").agg(n=("y", "size"), matches=("match", "nunique"), y=("y", "mean"), pe=("pe", "mean"),
                              yx=("yx", "mean"), px=("px", "mean"))
    a["ev_positioning"] = a.y - a.pe
    a["ev_structure"] = a.pe - D.pe.mean()
    a["tr_positioning"] = a.yx - a.px
    a["tr_structure"] = a.px - D.px.mean()
    a["ev_raw"] = a.y - D.y.mean()
    a["tr_raw"] = a.yx - D.yx.mean()
    return a


def _r(a, b):
    return dict(pearson=float(pearsonr(a, b)[0]), spearman=float(spearmanr(a, b)[0]))


def _two_way(D, ev, tr):
    """Defence effects after removing attacking-team effects: weighted least squares
    on team-match means, defence and attack indicators."""
    D = D.assign(ev=ev, tr=tr)
    tm = D.groupby(["team", "att", "match"]).agg(ev=("ev", "mean"), tr=("tr", "mean"), n=("ev", "size")).reset_index()
    Xd = pd.get_dummies(tm.team).values.astype(float)
    Xa = pd.get_dummies(tm.att).values.astype(float)[:, 1:]
    X = np.c_[Xd, Xa]
    w = np.sqrt(tm.n.values)
    ce = np.linalg.lstsq(X * w[:, None], tm.ev.values * w, rcond=None)[0][:Xd.shape[1]]
    cx = np.linalg.lstsq(X * w[:, None], tm.tr.values * w, rcond=None)[0][:Xd.shape[1]]
    return _r(ce, cx)


def teams(S: Study, st, t0, B=2000, seed=4):
    """Each defence splits into a structural part (how risky the passes it made
    opponents play are by location, direction and phase, against the league) and a
    positioning part (how many more of them it stopped than the league would).
    Both are computed from events and, in parallel, from tracking xpass."""
    S.set_dwell(st["dwell"])
    D = _team_parts(S, st, S.blkP & S.has_x, "map", True)
    T = _team_table(D)
    summ = dict(n_teams=int(len(T)), passes_per_team=float(T.n.mean()), matches_per_team=float(T.matches.mean()))
    rng = np.random.default_rng(seed)
    for part in ("positioning", "structure", "raw"):
        summ[part] = _r(T[f"ev_{part}"], T[f"tr_{part}"])
        bs = []
        for _ in range(B):
            s = T.iloc[rng.integers(0, len(T), len(T))]
            if s[f"ev_{part}"].std() > 0:
                bs.append(pearsonr(s[f"ev_{part}"], s[f"tr_{part}"])[0])
        summ[part]["pearson_ci90"] = np.percentile(bs, [5, 95]).tolist()
    summ["positioning_vs_structure_events"] = _r(T.ev_positioning, T.ev_structure)
    summ["positioning_vs_structure_tracking"] = _r(T.tr_positioning, T.tr_structure)
    # team-match level
    tm = D.groupby(["team", "match"]).agg(y=("y", "mean"), pe=("pe", "mean"), yx=("yx", "mean"), px=("px", "mean"), n=("y", "size"))
    summ["team_match_positioning"] = _r(tm.y - tm.pe, tm.yx - tm.px)
    summ["team_match_structure"] = _r(tm.pe - D.pe.mean(), tm.px - D.px.mean())
    summ["team_match_units"] = int(len(tm))
    # opponent-adjusted
    summ["opponent_adjusted_positioning"] = _two_way(D, D.y - D.pe, D.yx - D.px)
    summ["opponent_adjusted_structure"] = _two_way(D, D.pe, D.px)
    # split-half reliability of the events measure (alternate matches of each team)
    h = D.assign(res=D.y - D.pe).groupby(["team", "match"]).res.agg(["sum", "size"]).reset_index()
    h["half"] = h.groupby("team").cumcount() % 2
    hs = h.groupby(["team", "half"])[["sum", "size"]].sum()
    hh = (hs["sum"] / hs["size"]).unstack().dropna()
    summ["split_half_positioning_events"] = float(pearsonr(hh[0], hh[1])[0])
    # variants: structure from the cubic outcome model; events only (all phases, no phase label)
    var = {}
    for name, sel, structure, phase in (("cubic structure, blocks", S.blkP & S.has_x, "cubic", True),
                                        ("map by direction, all phases, no phase label", S.has_x, "map", False),
                                        ("cubic structure, all phases, no phase label", S.has_x, "cubic", False)):
        Tv = _team_table(_team_parts(S, st, sel, structure, phase))
        var[name] = dict(positioning=_r(Tv.ev_positioning, Tv.tr_positioning), structure=_r(Tv.ev_structure, Tv.tr_structure))
    summ["variants"] = var
    names = pd.concat([S.matches[["home_id", "home"]].set_axis(["team_id", "team_name"], axis=1),
                       S.matches[["away_id", "away"]].set_axis(["team_id", "team_name"], axis=1)]).drop_duplicates("team_id")
    T = T.reset_index().rename(columns={"team": "team_id"}).merge(names, on="team_id", how="left")
    T = T.sort_values("ev_positioning", ascending=False)
    _log("team decomposition done", t0)
    return T, summ, D


def _r2(X, y, groups=None):
    """R squared of a least-squares fit with intercept; with groups, each group is
    predicted from a fit on the others (out of sample)."""
    X = np.c_[np.ones(len(y)), X]
    if groups is None:
        p = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    else:
        p = np.empty(len(y))
        for g in np.unique(groups):
            tr, te = groups != g, groups == g
            p[te] = X[te] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


SCORE_SETS = {"raw stop rate, passes": ["ev_raw"], "raw stop rate, tracking": ["tr_raw"],
              "structure, passes": ["ev_structure"], "positioning, passes": ["ev_positioning"],
              "structure and positioning, passes": ["ev_structure", "ev_positioning"],
              "structure and positioning, tracking": ["tr_structure", "tr_positioning"]}


def _scores(D, by):
    a = D.groupby(by).agg(y=("y", "mean"), pe=("pe", "mean"), yx=("yx", "mean"), px=("px", "mean"),
                          n=("y", "size")).reset_index()
    a["ev_structure"], a["ev_positioning"], a["ev_raw"] = a.pe - D.pe.mean(), a.y - a.pe, a.y - D.y.mean()
    a["tr_structure"], a["tr_positioning"], a["tr_raw"] = a.px - D.px.mean(), a.yx - a.px, a.yx - D.yx.mean()
    return a


def chances(S: Study, D, B=2000, splits=2000, seed=6):
    """Do the two scores of a defence say how many chances it concedes? Shots
    conceded per team possession faced, against the scores of the same team-match
    (in sample, each team predicted from the others, and a match bootstrap);
    against the team's season scores; and across random halves of each team's
    matches (does positioning measured in one half predict shots in the other?)."""
    tm = _scores(D, ["team", "match"]).merge(S.C, on=["team", "match"])
    tm["shots_per_possession"] = tm.shots / tm.possessions
    out = dict(units=int(len(tm)), teams=int(tm.team.nunique()),
               shots_per_possession=float(tm.shots.sum() / tm.possessions.sum()),
               possessions_per_team_match=float(tm.possessions.mean()), shots=int(tm.shots.sum()))
    ycols = ("shots_per_possession", "shots", "goals")
    fits = {}
    for yc in ycols:
        y = tm[yc].values.astype(float)
        fits[yc] = {name: dict(r2=_r2(tm[c].values, y), r2_leave_team_out=_r2(tm[c].values, y, tm.team.values))
                    for name, c in SCORE_SETS.items()}
    out["fits"] = fits
    out["correlations"] = {c: float(pearsonr(tm[c], tm.shots_per_possession)[0])
                           for c in ("ev_structure", "ev_positioning", "ev_raw", "tr_structure", "tr_positioning", "tr_raw")}
    rng = np.random.default_rng(seed)
    rows = [np.nonzero(tm.match.values == m)[0] for m in tm.match.unique()]
    keep = ["structure and positioning, passes", "structure and positioning, tracking", "raw stop rate, passes"]
    bs, br = [], []
    y = tm.shots_per_possession.values
    for _ in range(B):
        i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        bs.append([_r2(tm[SCORE_SETS[k]].values[i], y[i]) for k in keep])
        br.append([pearsonr(tm[c].values[i], y[i])[0] for c in ("ev_structure", "ev_positioning")])
    bs, br = np.array(bs), np.array(br)
    out["r2_ci90"] = {k: np.percentile(bs[:, j], [5, 95]).tolist() for j, k in enumerate(keep)}
    out["r2_passes_minus_tracking_ci90"] = np.percentile(bs[:, 0] - bs[:, 1], [5, 95]).tolist()
    out["correlations_ci90"] = {c: np.percentile(br[:, j], [5, 95]).tolist()
                                for j, c in enumerate(("ev_structure", "ev_positioning"))}
    # season level: each team's scores against its shots per possession
    ts = _scores(D, ["team"]).merge(S.C.groupby("team")[["shots", "possessions", "goals"]].sum().reset_index(), on="team")
    ts["shots_per_possession"] = ts.shots / ts.possessions
    season = {}
    for c in ("ev_positioning", "tr_positioning", "ev_raw", "ev_structure"):
        bt = []
        for _ in range(B):
            s = ts.iloc[rng.integers(0, len(ts), len(ts))]
            if s[c].std() > 0:
                bt.append(pearsonr(s[c], s.shots_per_possession)[0])
        season[c] = dict(pearson=float(pearsonr(ts[c], ts.shots_per_possession)[0]),
                         pearson_ci90=np.percentile(bt, [5, 95]).tolist())
    out["season"] = season
    # random halves of each team's matches
    g = D.assign(r=D.y - D.pe, rx=D.yx - D.px).groupby(["team", "match"]).agg(
        r=("r", "sum"), rx=("rx", "sum"), pe=("pe", "sum"), n=("r", "size")).reset_index()
    g = g.merge(S.C, on=["team", "match"])
    league_pe = D.pe.mean()
    acc = []
    for _ in range(splits):
        g["h"] = g.groupby("team").match.transform(lambda m: rng.permutation(len(m)) % 2)
        a = g.groupby(["team", "h"])[["r", "rx", "pe", "n", "shots", "possessions"]].sum().reset_index()
        a["pos"], a["tpos"], a["struct"] = a.r / a.n, a.rx / a.n, a.pe / a.n - league_pe
        a["spp"] = a.shots / a.possessions
        w = a.pivot(index="team", columns="h").dropna()
        half = lambda c: pearsonr(w[c][0], w[c][1])[0]
        cross = lambda c: (pearsonr(w[c][0], w.spp[1])[0] + pearsonr(w[c][1], w.spp[0])[0]) / 2
        acc.append([half("pos"), half("tpos"), half("struct"), half("spp"),
                    cross("pos"), cross("tpos"), cross("spp"), len(w)])
    acc = np.array(acc)
    names = ["positioning_passes", "positioning_tracking", "structure_passes", "shots_per_possession"]
    out["halves"] = dict(
        teams=int(acc[0, -1]), splits=int(splits),
        repeat={k: float(acc[:, j].mean()) for j, k in enumerate(names)},
        predicts_other_half_shots={k: float(acc[:, 4 + j].mean()) for j, k in
                                   enumerate(("positioning_passes", "positioning_tracking", "shots_per_possession"))})
    return out, ts


def tracking_gap(S: Study, sP, B, seed=3):
    """Where tracking still adds: by block, the AUC of xpass minus that of the
    structure model from passes, the share of xpass's gain over length that the
    passes recover, and a match bootstrap."""
    sel, y = S.blkP & S.has_x, S.y
    rows = [np.nonzero(sel & (S.mid == m))[0] for m in S.all_matches]

    def stats(ip):
        r = []
        for k in (1, 2, 3):
            i = ip[S.phP[ip] == k]
            a = {n: VAL.auc(sP[n][i], y[i]) for n in ("length", "passes", "tracking", "xpass")}
            r.append([a["xpass"] - a["passes"], (a["passes"] - a["length"]) / (a["xpass"] - a["length"]),
                      a["passes"], a["tracking"], a["xpass"]])
        return np.array(r)

    point = stats(np.nonzero(sel)[0])
    rng = np.random.default_rng(seed)
    bs = np.array([stats(np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])) for _ in range(B)])
    out = {}
    for j, name in enumerate(BLOCKS):
        out[name] = dict(gap=float(point[j, 0]), gap_ci90=np.percentile(bs[:, j, 0], [5, 95]).tolist(),
                         share=float(point[j, 1]), share_ci90=np.percentile(bs[:, j, 1], [5, 95]).tolist(),
                         auc_passes=float(point[j, 2]), auc_tracking=float(point[j, 3]), auc_xpass=float(point[j, 4]))
    out["medium_minus_high_gap_ci90"] = np.percentile(bs[:, 1, 0] - bs[:, 0, 0], [5, 95]).tolist()
    return out


def defensive_density(S: Study, st, t0):
    """The full model of the earlier Defensive Density paper on block passes:
    avoidance A from which lane attackers chose (conditional logit with
    nu * ln(value), as in the paper), interception I from where passes were
    stopped, and defensive density D = A + I per metre. Fitted on the 16 training
    matches; scored on the four held-out matches by the choice log-likelihood per
    pass against the paper's Equal and Flat baselines, and by lane agreement with
    -ln xpass of SkillCorner's passing options."""
    S.set_dwell(0)
    v = S.value(S.train)
    pm, pt = S.pmask(S.train) & S.blkP, S.pmask(S.test) & S.blkP

    def paper(cd):
        cd.X = np.log(np.clip(cd.X[:, :1], 1e-6, None))
        return cd

    # smoothing chosen as in the paper: match-blocked four-fold cross-validation
    # of the choice log-likelihood on the training matches
    cv = {}
    folds = np.array_split(np.sort(S.train), 4)
    for s in SIGMA_A_GRID:
        tot = 0.0
        for f in folds:
            rest = np.setdiff1d(S.train, f)
            vf = S.value(rest)
            Af, nf, _ = M.fit_avoidance(S.g, paper(S.choice(S.pmask(rest) & S.blkP, vf)), s, S.Q)
            tot += M.choice_score(Af, nf, paper(S.choice(S.pmask(f) & S.blkP, vf)))
        cv[s] = tot
    sigma = max(cv, key=cv.get)
    tr, te = paper(S.choice(pm, v)), paper(S.choice(pt, v))
    A, nu, _ = M.fit_avoidance(S.g, tr, sigma, S.Q)

    def flat(cd):   # one density everywhere: a length penalty and no map
        metres = np.asarray(cd.Lam.sum(axis=1)).ravel()
        return M.ChoiceData(sp.csr_matrix((cd.n_lanes, S.g.C)), np.c_[cd.X, -metres], cd.start, cd.chosen, cd.n_lanes)

    _, b0, _ = M.fit_avoidance(S.g, flat(tr), 1.0, S.Q)
    n = len(te.start)
    sizes = np.diff(np.r_[te.start, te.n_lanes])
    ll = M.choice_score(A, nu, te)
    ll_flat = M.choice_score(np.zeros(S.g.C), b0, flat(te))
    ll_equal = -float(np.log(sizes).sum())
    I = S.fit_I(pm, st["sigma_original"])
    rte = S.rmask(S.test) & S.blkR
    y, L, Lam = S.ray_y[rte], S.R.len.values[rte], S.ray0[rte]
    agree = {k: VAL.partial_spearman(Lam @ m, y, L) for k, m in (("A", A), ("I", I), ("D", A + I))}
    _log("defensive density done", t0)
    return {"sigma_A": float(sigma), "cv": {str(k): float(x) for k, x in cv.items()}, "nu": float(nu[0]), "flat_density_per_m": float(b0[1]), "n_test_passes": int(n),
            "choice_gain_vs_equal": (ll - ll_equal) / n, "choice_gain_vs_flat": (ll - ll_flat) / n,
            "likelihood_ratio_vs_equal": float(np.exp((ll - ll_equal) / n)),
            "likelihood_ratio_vs_flat": float(np.exp((ll - ll_flat) / n)),
            "agreement_with_xpass": agree,
            "mean_per_100m": {"A": float(100 * A.mean()), "I": float(100 * I.mean())}}


# ---------------------------------------------------------------------------
def run(data_dir, out_dir, grid_size=5.0, B=200, seed=2026, stop_rule="next_possession", figures_too=True, extras=True):
    """Every number of the entry. extras=False skips the learning curve, the
    anisotropy bootstrap, and the team variants (robustness)."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    S = Study(data_dir, grid_size, seed, stop_rule=stop_rule)
    S.out = out_dir
    _log(f"tables: {len(S.P)} passes, {len(S.R)} options, {len(S.all_matches)} matches; "
         f"held-out matches {S.test.tolist()}", t0)
    st, cv = choose_settings(S, t0)
    _log(f"chosen settings {st}", t0)
    lad, sP, sR = crossfit_ladder(S, st, B, t0)
    ax = adds_to_xpass(S, sP)
    an = anisotropy(S, sR, B if extras else 50)
    _log("anisotropy done", t0)
    lc = learning_curve(S, st, t0) if extras else None
    T, tsum, D = teams(S, st, t0, B=2000 if extras else 200)
    ch, ts = chances(S, D, B=2000 if extras else 200, splits=2000 if extras else 200)
    T = T.merge(ts[["team", "shots", "possessions", "goals", "shots_per_possession"]].rename(
        columns={"team": "team_id", "shots": "shots_conceded", "possessions": "possessions_faced",
                 "goals": "goals_conceded"}), on="team_id", how="left")
    T.to_csv(os.path.join(out_dir, "teams.csv"), index=False)
    _log("chances done", t0)
    gap = tracking_gap(S, sP, B)
    dd = defensive_density(S, st, t0)
    S.set_dwell(st["dwell"])
    full = dict(map=S.fit_map(np.ones(len(S.P), bool), "phase_direction", st["sigma_map"]),
                isotropic=S.fit_map(np.ones(len(S.P), bool), "phase", st["sigma_map"]),
                reference=S.fit_reference(S.blkR, "phase_direction", st["sigma_reference"])[0],
                grid_m=grid_size)
    np.save(os.path.join(out_dir, "maps_full.npy"), full, allow_pickle=True)
    results = dict(settings=dict(grid_m=grid_size, reach_m=S.reach, stop_rule=stop_rule, seed=seed, chosen=st,
                                 held_out_matches=S.test.tolist(), n_matches=int(len(S.all_matches)),
                                 n_passes=int(len(S.P)), n_options=int(len(S.R)), stopped_share=float(S.P.stopped.mean()),
                                 lofted_share=float(S.lofted.mean()), bootstrap_draws=B),
                   cv={k: {str(a): b for a, b in v.items()} for k, v in cv.items()},
                   phase_labels=phase_labels(S), ladder=lad, adds_to_xpass=ax, anisotropy=an,
                   learning_curve=lc, teams=tsum, chances=ch, tracking_gap=gap, defensive_density=dd)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    if not figures_too:
        return results
    from . import figures
    figures.figure_direction(S, full, an, os.path.join(out_dir, "fig1_direction.png"))
    figures.figure_validation(lad, lc, T, tsum, ch, os.path.join(out_dir, "fig2_validation.png"))
    _log("figures written", t0)
    return results
