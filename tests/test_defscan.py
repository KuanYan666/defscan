"""Checks of the geometry, the penalty and both estimators on simulated data.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import defscan  # noqa: E402
from defscan import models as M  # noqa: E402
from defscan import validate as VAL  # noqa: E402
from defscan.grid import Grid  # noqa: E402


def true_density(x):
    """A block whose stopping density rises across x = 70 m (stops per metre)."""
    return 0.004 + 0.03 / (1 + np.exp(-(np.asarray(x) - 70.0) / 5.0))


def simulate_passes(n, seed=0, step=0.25, scale=1.0, forward_factor=1.0):
    """Ground passes on random lanes, each stopped according to the survival law
    exp(-integral of the true density along the lane). The density is multiplied
    by `scale`, and by `forward_factor` on forward lanes."""
    rng = np.random.default_rng(seed)
    sx, sy = rng.uniform(5, 100, n), rng.uniform(5, 63, n)
    ang, length = rng.uniform(0, 2 * np.pi, n), rng.uniform(5, 30, n)
    tx = np.clip(sx + length * np.cos(ang), 0.5, 104.5)
    ty = np.clip(sy + length * np.sin(ang), 0.5, 67.5)
    L = np.hypot(tx - sx, ty - sy)
    s = np.arange(0, 35, step)[None, :]
    frac = np.minimum(s / np.maximum(L[:, None], 1e-9), 1.0)
    xs = sx[:, None] + frac * (tx - sx)[:, None]
    fwd = np.degrees(np.arctan2(np.abs(ty - sy), tx - sx)) < 45
    mult = scale * np.where(fwd, forward_factor, 1.0)[:, None]
    hazard = np.cumsum(mult * true_density(xs) * step * (s < L[:, None]), axis=1)
    e = rng.exponential(size=n)
    stopped = hazard[:, -1] > e
    k = np.argmax(hazard > e[:, None], axis=1)
    f = np.where(stopped, np.minimum(s[0, k] / np.maximum(L, 1e-9), 1.0), 1.0)
    return pd.DataFrame(dict(sx=sx, sy=sy, ex=sx + f * (tx - sx), ey=sy + f * (ty - sy), tx=tx, ty=ty,
                             stopped=stopped.astype(int), match_id=np.arange(n) % 8))


class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.g = Grid(5.0)

    def test_horizontal_segment(self):
        M = self.g.segments([2.0], [3.0], [23.0], [3.0]).toarray().ravel()
        cells = self.g.cell(np.array([2.5, 7.5, 12.5, 17.5, 22.5]), np.full(5, 3.0))
        np.testing.assert_allclose(M[cells], [3, 5, 5, 5, 3])
        self.assertAlmostEqual(M.sum(), 21.0)

    def test_diagonal_and_inside_cell(self):
        M = self.g.segments([1.0, 6.0], [1.0, 6.0], [41.0, 9.0], [31.0, 8.0])
        np.testing.assert_allclose(np.asarray(M.sum(axis=1)).ravel(), [50.0, np.hypot(3, 2)])
        self.assertEqual(M[1].nnz, 1)

    def test_grid_covers_pitch(self):
        self.assertEqual((self.g.nx, self.g.ny), (21, 14))
        self.assertAlmostEqual(self.g.x_edges[-1], 105.0)
        self.assertAlmostEqual(self.g.y_edges[-1], 68.0)

    def test_roughness_penalty(self):
        Q = self.g.roughness_matrix()
        v = np.random.default_rng(1).normal(size=self.g.C)
        a, b = self.g.neighbours()
        self.assertAlmostEqual(float(v @ (Q @ v)), float(((v[a] - v[b]) ** 2).sum()), places=8)
        self.assertAlmostEqual(float(np.abs(Q @ np.ones(self.g.C)).max()), 0.0)


class TestInterception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.P = simulate_passes(40_000)
        cls.m = defscan.scan(cls.P, sigma=3.0)

    def test_recovers_true_density(self):
        ok = self.m.supported()
        r = np.corrcoef(self.m.I[ok], true_density(self.m.grid.cx[ok]))[0, 1]
        self.assertGreater(r, 0.95)

    def test_front_near_true_rise(self):
        self.assertLess(abs(self.m.front() - 70.0), 4.0)

    def test_completion_is_a_probability(self):
        p = self.m.completion([20, 60], [34, 34], [40, 90], [34, 34])
        self.assertTrue(((p > 0) & (p <= 1)).all())
        self.assertGreater(p[0], p[1])   # the lane through the block is riskier

    def test_lofted_counts_only_ends(self):
        P = self.P.head(200).copy()
        P["lofted"] = True
        m = defscan.scan(P)
        self.assertAlmostEqual(m.travel.sum(), 2 * 5.0 * len(P))

    def test_choose_sigma_returns_a_candidate(self):
        best, scores = defscan.choose_sigma(self.P.head(8000), candidates=(1, 3, 10))
        self.assertIn(best, scores)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            defscan.scan(self.P.drop(columns="stopped"))
        with self.assertRaises(ValueError):
            defscan.scan(self.P.assign(sx=self.P.sx * 2))


class TestReference(unittest.TestCase):
    def test_recovers_attenuation(self):
        rng = np.random.default_rng(2)
        n = 20_000
        sx, sy = rng.uniform(5, 100, n), rng.uniform(5, 63, n)
        ox = np.clip(sx + rng.uniform(-25, 25, n), 0.5, 104.5)
        oy = np.clip(sy + rng.uniform(-25, 25, n), 0.5, 67.5)
        g = Grid(5.0)
        hazard = g.segments(sx, sy, ox, oy) @ true_density(g.cx)
        xpass = np.exp(-(0.1 + hazard + rng.normal(0, 0.03, n)))
        m, alpha = defscan.reference_scan(pd.DataFrame(dict(sx=sx, sy=sy, ox=ox, oy=oy, xpass=xpass)), sigma=30)
        ok = m.supported()
        self.assertGreater(np.corrcoef(m.I[ok], true_density(g.cx[ok]))[0, 1], 0.95)
        self.assertLess(abs(alpha - 0.1), 0.03)


class TestValidation(unittest.TestCase):
    def test_partial_spearman_removes_length(self):
        rng = np.random.default_rng(3)
        length = rng.uniform(5, 30, 5000)
        self.assertLess(abs(VAL.partial_spearman(length, length + rng.normal(0, 1, 5000), length)), 0.05)
        signal = rng.normal(size=5000)
        self.assertGreater(VAL.partial_spearman(signal, signal + length / 10, length), 0.8)

    def test_auc(self):
        self.assertAlmostEqual(VAL.auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])), 1.0)




class TestDirection(unittest.TestCase):
    def test_direction_bins(self):
        d = M.direction_bin([10, 10, 0, -10, -10, -10], [0, 9, 10, 0, 9, 11])
        np.testing.assert_array_equal(d, [0, 0, 1, 2, 2, 1])

    def test_dwell_adds_metres_in_end_cell(self):
        g = Grid(5.0)
        Lam = g.segments([2.0], [3.0], [23.0], [3.0])
        D = M.with_dwell(Lam, g.cell(np.array([23.0]), np.array([3.0])), 10.0).toarray().ravel()
        self.assertAlmostEqual(D.sum(), 31.0)
        self.assertAlmostEqual(D[g.cell(np.array([22.5]), np.array([3.0]))[0]], 13.0)

    def test_directional_scan_finds_forward_excess(self):
        P = simulate_passes(40_000, seed=3, forward_factor=3.0)
        d = defscan.directional_scan(P, sigma=3.0, dwell=0.0)
        f, lat = d.scans["forward"], d.scans["lateral"]
        ok = f.supported() & lat.supported()
        ratio = np.exp(np.median(np.log(f.I[ok] / lat.I[ok])))
        self.assertGreater(ratio, 2.0)
        self.assertLess(ratio, 4.5)
        p = d.completion([30, 30], [34, 34], [50, 30], [34, 54])
        self.assertLess(p[0], p[1])


class TestStructure(unittest.TestCase):
    def test_cubic_features(self):
        X = M.cubic_features(np.ones(5), np.ones(5), np.ones(5), np.ones(5), np.zeros((5, 3)))
        self.assertEqual(X.shape, (5, 37))

    def test_logistic_recovers_coefficients(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(20_000, 2))
        y = rng.random(20_000) < 1 / (1 + np.exp(-(-1.0 + X @ np.array([2.0, -1.0]))))
        a, b = M.fit_logistic(X, y, C=1e6)
        self.assertAlmostEqual(a, -1.0, delta=0.08)
        np.testing.assert_allclose(b, [2.0, -1.0], atol=0.08)


class TestTeams(unittest.TestCase):
    def test_two_parts(self):
        """Team 4 defends a denser block (positioning); team 3 faces passes deep in
        the defending half, where the block is denser (structure)."""
        parts = []
        for t, sc in enumerate((1.0, 1.0, 1.0, 1.0, 1.8)):
            P = simulate_passes(30_000 if t == 3 else 10_000, seed=10 + t, scale=sc)
            if t == 3:
                P = P[P.sx > 60].reset_index(drop=True)
            parts.append(P.assign(def_team=t))
        T = defscan.team_profiles(pd.concat(parts, ignore_index=True), sigma=3.0, dwell=0.0)
        self.assertEqual(T.positioning.idxmax(), 4)
        self.assertEqual(T.structure.idxmax(), 3)
        self.assertGreater(T.loc[4, "positioning"] - T.positioning.drop(4).max(), 0.02)


class TestChances(unittest.TestCase):
    def test_chances_table(self):
        """Possessions faced, shots and goals conceded are counted for the defending team."""
        from defscan import tables
        ev = pd.DataFrame(dict(event_type=["player_possession"] * 5, match_id=1, team_id=[10, 10, 20, 10, 20],
                               first_player_possession_in_team_possession=[True, False, True, "True", "false"],
                               end_type=["pass", "shot", "shot", "pass", "pass"], period=1,
                               team_out_of_possession_phase_type="low_block"))
        ms = pd.DataFrame(dict(match_id=[1], home_id=[10], away_id=[20], home_score=[2], away_score=[1],
                               pitch_length=[105.0], pitch_width=[68.0]))
        C = tables.build_chances(ev, ms).set_index("team")
        self.assertEqual(C.loc[20, "possessions"], 2)    # team 10's possessions, faced by team 20
        self.assertEqual(C.loc[20, "shots"], 1)
        self.assertEqual(C.loc[10, "shots"], 1)
        self.assertEqual(C.loc[20, "goals"], 2)
        self.assertEqual(C.loc[10, "goals"], 1)

    def test_out_of_sample_r2(self):
        """In-sample R squared is exact on a linear outcome; leaving groups out stays close."""
        from defscan.pipeline import _r2
        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 2))
        y = 1 + X @ [0.5, -0.3]
        g = np.repeat(np.arange(6), 10)
        self.assertAlmostEqual(_r2(X, y), 1.0, places=9)
        self.assertAlmostEqual(_r2(X, y, g), 1.0, places=9)
        self.assertLess(_r2(X, y + rng.normal(size=60), g), _r2(X, y + rng.normal(size=60)) + 0.2)


class TestAvoidance(unittest.TestCase):
    def test_recovers_avoided_zone(self):
        """Attackers avoid lanes through a defended zone (x 60 to 80 m), as in the
        conditional logit of the Defensive Density paper; the fitted avoidance
        density is higher there than elsewhere."""
        g, rng = Grid(5.0), np.random.default_rng(4)
        A_true = np.where((g.cx > 60) & (g.cx < 80), 0.08, 0.0)
        rows = []
        for _ in range(4000):
            sx, sy = rng.uniform(30, 100), rng.uniform(5, 63)
            cells = np.nonzero(np.hypot(g.cx - sx, g.cy - sy) <= 25)[0]
            u = -np.asarray(g.segments(np.full(len(cells), sx), np.full(len(cells), sy), g.cx[cells], g.cy[cells]) @ A_true).ravel()
            pr = np.exp(u - u.max()); pr /= pr.sum()
            c = cells[rng.choice(len(cells), p=pr)]
            rows.append((sx, sy, g.cx[c], g.cy[c]))
        P = pd.DataFrame(rows, columns=["sx", "sy", "tx", "ty"])
        cd = M.choice_data(g, P, 25.0, np.ones(g.C))
        cd.X = np.zeros((cd.n_lanes, 1))
        A, _, _ = M.fit_avoidance(g, cd, 30.0)
        zone = (g.cx > 62) & (g.cx < 78)
        side = (g.cx > 35) & (g.cx < 55)
        self.assertGreater(A[zone].mean() - A[side].mean(), 0.03)


class TestStructureModel(unittest.TestCase):
    def test_learns_risk_from_geometry(self):
        P = simulate_passes(6000, seed=7)
        m = defscan.structure_model(P)
        p = m.predict(P)
        self.assertTrue(((p > 0) & (p < 1)).all())
        self.assertGreater(VAL.auc(p, P.stopped.values), 0.6)

    def test_phase_indicators(self):
        P = simulate_passes(3000, seed=8).assign(phase=lambda d: np.where(d.match_id % 2, "high", "low"))
        m = defscan.structure_model(P, phase="phase")
        self.assertEqual(set(m.phases), {"high", "low"})
        self.assertEqual(len(m.predict(P)), len(P))


try:
    import kloppy  # noqa: F401
    from kloppy.domain import EventType, PassResult, PassType, PassQualifier, SetPieceQualifier, SetPieceType
    HAVE_KLOPPY = True
except ImportError:
    HAVE_KLOPPY = False


@unittest.skipUnless(HAVE_KLOPPY, "kloppy not installed")
class TestKloppy(unittest.TestCase):
    """from_kloppy on a hand-made dataset in kloppy's own coordinates (0 to 1, y down)."""

    def _dataset(self):
        from types import SimpleNamespace as NS
        home, away = NS(name="Home", team_id="h"), NS(name="Away", team_id="a")

        def ev(x0, y0, x1, y1, result, team, quals=()):
            e = NS(event_type=EventType.PASS, result=result, team=team, period=NS(id=1),
                   coordinates=NS(x=x0, y=y0), receiver_coordinates=NS(x=x1, y=y1), qualifiers=list(quals))
            e.get_qualifier_value = lambda cls, e=e: next((q.value for q in e.qualifiers if isinstance(q, cls)), None)
            return e
        events = [ev(0.5, 0.5, 0.7, 0.25, PassResult.COMPLETE, home),
                  ev(0.2, 0.9, 0.4, 0.9, PassResult.INCOMPLETE, away, [PassQualifier(value=PassType.HIGH_PASS)]),
                  ev(0.1, 0.1, 0.3, 0.1, PassResult.OUT, home),
                  ev(0.0, 0.0, 0.2, 0.2, PassResult.COMPLETE, home, [SetPieceQualifier(value=SetPieceType.THROW_IN)])]
        meta = NS(teams=[home, away], game_id=None)
        ds = NS(events=events, metadata=meta)
        ds.transform = lambda **kw: ds
        return ds

    def test_table(self):
        P = defscan.from_kloppy(self._dataset(), match_id=9)
        self.assertEqual(len(P), 2)                      # out of play and the throw-in are left out
        np.testing.assert_allclose(P.loc[0, ["sx", "sy", "ex", "ey"]].to_numpy(float), [52.5, 34.0, 73.5, 51.0])
        self.assertEqual(P.stopped.tolist(), [0, 1])
        self.assertEqual(P.lofted.tolist(), [0, 1])
        self.assertEqual(P.def_team.tolist(), ["Away", "Home"])
        self.assertTrue((P.match_id == 9).all())


if __name__ == "__main__":
    unittest.main()
