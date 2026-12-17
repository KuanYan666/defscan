"""The two figures of the entry."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .tables import L_STD, W_STD

from matplotlib import font_manager as _fm

# dark "scanner" style, matching the video slides: cyan for passes, amber for tracking
CMAP = LinearSegmentedColormap.from_list("scan", ["#0B1A33", "#103A6B", "#1673B8", "#2BB6E8", "#7BEBFF", "#E9FCFF"])
EVENTS, TRACKING, THIRD = "#3DE0FF", "#FFB547", "#A78BFA"
INK, INK2, GRID, NODATA = "#E6EDF7", "#94A3BF", "#1C2A44", "#2A3142"
BG, LINE, PITCH = "#070B14", "#2B3D5E", "#8FA3C4"
PHASES = [("high_block", "High"), ("medium_block", "Medium"), ("low_block", "Low")]
_have = {f.name for f in _fm.fontManager.ttflist}
FONT = next((f for f in ("Inter", "Helvetica Neue", "Helvetica", "Arial") if f in _have), "DejaVu Sans")

plt.rcParams.update({"font.family": FONT, "font.size": 10, "axes.edgecolor": LINE, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 11,
                     "axes.titlecolor": INK, "axes.facecolor": BG, "figure.facecolor": BG,
                     "axes.spines.top": False, "axes.spines.right": False})


def _dot(ax, x, y, colr, mk="o", ms=8, label=None):
    """A marker with a soft glow, as on the slides."""
    for k, a in ((2.4, 0.10), (1.7, 0.18)):
        ax.plot(x, y, mk, color=colr, ms=ms * k, alpha=a, mew=0)
    ax.plot(x, y, mk, color=colr, ms=ms, mec=BG, mew=1.2, label=label)


def _pitch(ax):
    kw = dict(color=PITCH, lw=0.8, alpha=0.6, zorder=3)
    ax.plot([0, L_STD, L_STD, 0, 0], [0, 0, W_STD, W_STD, 0], **kw)
    ax.plot([L_STD / 2] * 2, [0, W_STD], **kw)
    for x0, s in ((0, 1), (L_STD, -1)):
        ax.plot([x0, x0 + s * 16.5, x0 + s * 16.5, x0], [13.85, 13.85, 54.15, 54.15], **kw)
        ax.plot([x0, x0 + s * 5.5, x0 + s * 5.5, x0], [24.85, 24.85, 43.15, 43.15], **kw)
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(L_STD / 2 + 9.15 * np.cos(t), W_STD / 2 + 9.15 * np.sin(t), **kw)
    ax.set_xlim(0, L_STD)
    ax.set_ylim(0, W_STD)
    ax.set_aspect("equal")
    ax.set_xticks([0, 35, 70, 105])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def _show_map(ax, g, v, ok, vmax):
    ax.set_facecolor(NODATA)
    im = ax.imshow(np.where(ok, 100 * np.clip(v, 0, None), np.nan).reshape(g.nx, g.ny).T, origin="lower",
                   extent=[0, L_STD, 0, W_STD], cmap=CMAP, vmin=0, vmax=vmax, interpolation="nearest", zorder=1)
    _pitch(ax)
    return im


def figure_direction(S, full, an, path, phase=2):
    """a-c: the medium-block map learned from passes, one panel per direction of
    travel; d: the forward map fitted to tracking xpass instead; e: forward against
    lateral risk per metre on options from the same start cell, by block phase."""
    g = S.g
    fig = plt.figure(figsize=(12.4, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
    gP, gR = S.phP * 3 + S.dirP, S.phR * 3 + S.dirR
    need = 2.0 * g.g ** 2
    oks = [np.asarray(S.path[S.blkP & (gP == phase * 3 + d)].sum(axis=0)).ravel() >= need for d in range(3)]
    ok_ref = np.asarray(S.ray[S.blkR & (gR == phase * 3)].sum(axis=0)).ravel() >= need
    vmax = 100 * np.percentile(np.concatenate([full["map"][phase * 3 + d][oks[d]] for d in range(3)]), 98)
    for d, lab in enumerate(("Forward lanes", "Lateral lanes", "Backward lanes")):
        ax = fig.add_subplot(gs[0, d])
        im = _show_map(ax, g, full["map"][phase * 3 + d], oks[d], vmax)
        ax.set_title(f"{'abc'[d]}  {lab}, from passes", loc="left", fontweight="bold")
        if d == 0:
            ax.set_ylabel("medium block", fontsize=10)
    ax = fig.add_subplot(gs[1, 0])
    _show_map(ax, g, full["reference"][phase * 3], ok_ref, vmax)
    ax.set_title("d  Forward lanes, from tracking xpass", loc="left", fontweight="bold")
    ax.set_xlabel("metres from the attacking team's goal line  (attack →)", fontsize=9)
    cb = fig.colorbar(im, ax=fig.axes[:4], orientation="vertical", fraction=0.025, pad=0.01, aspect=40)
    cb.outline.set_edgecolor(LINE)
    cb.set_label("stopping density per 100 m of ball travel (grey: too little data)", fontsize=9)
    ax = fig.add_subplot(gs[1, 1:])
    for j, (col, colr, lab, mk) in enumerate((("tracking", TRACKING, "tracking xpass", "o"),
                                                ("map", EVENTS, "passes, direction-aware map", "o"),
                                                ("isotropic", INK2, "passes, same map without direction", "s"))):
        off = (j - 1) * 0.2
        for i, (pname, _) in enumerate(PHASES):
            a = an[pname]
            v = a[f"{col}_forward_over_lateral"]
            lo, hi = a[f"{col}_forward_over_lateral_ci90"]
            ax.plot([i + off] * 2, [lo, hi], color=colr, lw=1.6, solid_capstyle="round")
            _dot(ax, i + off, v, colr, mk=mk, label=lab if i == 0 else None)
            ax.text(i + off + 0.05, v, f"{v:.1f}", fontsize=8, color=INK2, va="center")
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{p} block" for _, p in PHASES])
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(0.8, None)
    ax.set_ylabel("risk per metre, forward ÷ lateral")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title("e  Forward against lateral options from the same cell (8–20 m, all 20 matches)", loc="left",
                 fontweight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def figure_validation(lad, lc, T, tsum, ch, path):
    """a: cross-fitted AUC ladder; b: learning curve; c: positioning from passes
    against tracking; d: positioning against the shots a defence concedes."""
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.8), constrained_layout=True,
                            gridspec_kw=dict(width_ratios=[1.25, 1]))
    _ladder_panel(axs[0, 0], lad)
    if lc is not None:
        _learning_panel(axs[0, 1], lc)
    else:
        axs[0, 1].axis("off")
    todo = [_team_panel(axs[1, 0], T, tsum, "positioning", "c  Positioning: stops beyond what the passes predict",
                        "from passes: stop rate minus expected (percentage points)",
                        "from tracking: difficulty minus expected (logit)"),
            _chances_panel(axs[1, 1], T, ch)]
    # fix the layout first, so the names are placed where the dots finally sit
    fig.canvas.draw()
    fig.set_layout_engine("none")
    if "team_name" in T:
        for args in todo:
            _labels(*args, list(T["team_name"]))
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def _ladder_panel(ax, lad):
    rows = [("length", INK2), ("original", EVENTS), ("map", EVENTS), ("passes", EVENTS),
            ("reference", TRACKING), ("tracking", TRACKING), ("xpass", TRACKING)]
    ys = np.arange(len(rows))[::-1]
    lo = lad["length"]["auc"]
    for y, (k, colr) in zip(ys, rows):
        a = lad[k]["auc"]
        ax.plot([0.6, a], [y, y], color=colr, lw=2, alpha=0.3, solid_capstyle="round")
        _dot(ax, a, y, colr)
        ax.text(a + 0.006, y, f"{a:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([lad[k]["label"] for k, _ in rows])
    ax.set_xlim(0.6, 0.96)
    ax.set_ylim(-1.75, len(rows) - 0.4)
    ax.set_xlabel("AUC for stopped block-phase passes, each match predicted from the others")
    ax.grid(axis="x", color=GRID, lw=0.6)
    yx = ys[-1]
    ax.annotate("", xy=(lad["xpass"]["auc"], yx - 0.55), xytext=(lad["tracking"]["auc"], yx - 0.55),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
    ax.text((lad["xpass"]["auc"] + lad["tracking"]["auc"]) / 2, yx - 0.7, "momentary layer: tracking only",
            ha="center", va="top", fontsize=8, color=INK2)
    ax.text(0.605, yx - 0.7, "share of xpass's gain over length\n"
            f"structure from passes: {100 * lad['passes']['share_of_xpass_lift']:.0f}%\n"
            f"structure from tracking: {100 * lad['tracking']['share_of_xpass_lift']:.0f}%", fontsize=8, color=INK2, va="top")
    hs = [plt.Line2D([], [], color=EVENTS, marker="o", lw=0, label="events only"),
          plt.Line2D([], [], color=TRACKING, marker="o", lw=0, label="uses tracking")]
    ax.legend(handles=hs, loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title("a  What passes alone recover", loc="left", fontweight="bold")


def _learning_panel(ax, lc):
    for key, colr, lab, dy in (("passes", EVENTS, "structure from passes", 0.004), ("tracking", TRACKING, "structure from tracking", -0.004),
                               ("map", THIRD, "map from passes", 0.0)):
        ks = sorted(int(k) for k in lc[key])
        m = np.array([lc[key][str(k)]["mean"] for k in ks])
        lo = np.array([lc[key][str(k)]["min"] for k in ks])
        hi = np.array([lc[key][str(k)]["max"] for k in ks])
        ax.fill_between(ks, lo, hi, color=colr, alpha=0.15, lw=0)
        ax.plot(ks, m, "-", color=colr, lw=2)
        _dot(ax, ks, m, colr, ms=6)
        ax.text(ks[-1] * 1.12, m[-1] + dy, lab, color=INK, fontsize=8.5, va="center", ha="left")
    ax.axhline(lc["xpass_on_test"], color=TRACKING, lw=1, ls=(0, (4, 3)))
    ax.text(1, lc["xpass_on_test"] + 0.003, "SkillCorner xpass", fontsize=8.5, color=INK2, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_xlim(0.8, 70)
    ax.set_xlabel("training matches (8 random draws; band = range)")
    ax.set_ylabel("AUC on four held-out matches")
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("b  How much data passes need", loc="left", fontweight="bold")


SHORT = {"Melbourne City": "Melb. City", "Melbourne V FC": "Melb. Victory", "Western United": "W. United",
         "Sydney FC": "Sydney", "Auckland FC": "Auckland", "Brisbane FC": "Brisbane", "Adelaide United": "Adelaide",
         "Macarthur FC": "Macarthur", "Wellington P FC": "Wellington", "CC Mariners": "Mariners",
         "Perth Glory": "Perth", "Western Sydney": "W. Sydney"}


def _team_panel(ax, T, tsum, part, title, xlabel, ylabel):
    x, y = 100 * T[f"ev_{part}"].values, T[f"tr_{part}"].values
    b = np.polyfit(x, y, 1)
    xx = np.linspace(x.min(), x.max(), 2)
    ax.plot(xx, np.polyval(b, xx), color=INK2, lw=1, ls=(0, (4, 3)))
    _dot(ax, x, y, EVENTS)
    ax.set_xlim(x.min() - 0.06 * np.ptp(x), x.max() + 0.18 * np.ptp(x))   # room for the names on the right
    s = tsum[part]
    lo, hi = s["pearson_ci90"]
    other = "structure" if part == "positioning" else "positioning"
    o = tsum[other]
    box = ax.text(0.03, 0.97, f"{tsum['n_teams']} defences, blocks\nr = {s['pearson']:.2f} (90% {lo:.2f} to {hi:.2f})\n"
                  f"{other}: r = {o['pearson']:.2f} (90% {o['pearson_ci90'][0]:.2f} to {o['pearson_ci90'][1]:.2f})",
                  transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color=GRID, lw=0.6)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
    return ax, x, y, [box]


def _labels(ax, x, y, avoid, names):
    """Team names beside their dots, each put where it overlaps the fewest other
    names, dots and text boxes."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[x, y])
    rad = 7 * fig.dpi / 72
    dots = [(px - rad, py - rad, px + rad, py + rad) for px, py in pts]
    frame = ax.get_window_extent(r)
    boxes = [tuple(t.get_window_extent(r).extents) for t in avoid]

    def clash(b, own):
        area = 0.0
        for i, o in enumerate(boxes + dots):
            if i == len(boxes) + own:
                continue
            w = min(b[2], o[2]) - max(b[0], o[0])
            h = min(b[3], o[3]) - max(b[1], o[1])
            area += max(w, 0) * max(h, 0)
        out = max(frame.x0 - b[0], 0) + max(b[2] - frame.x1, 0) + max(frame.y0 - b[1], 0) + max(b[3] - frame.y1, 0)
        return area + 50 * out

    cands = [((6, 3), "left", "bottom"), ((-6, 3), "right", "bottom"), ((6, -3), "left", "top"),
             ((-6, -3), "right", "top"), ((0, 8), "center", "bottom"), ((0, -8), "center", "top")]
    order = np.argsort([-sum(np.hypot(*(pts[i] - pts[j])) < 60 for j in range(len(pts))) for i in range(len(pts))],
                       kind="stable")
    for i in order:
        best = None
        for k, (off, ha, va) in enumerate(cands):
            t = ax.annotate(SHORT.get(names[i], names[i]), (x[i], y[i]), xytext=off, textcoords="offset points",
                            ha=ha, va=va, fontsize=7.5, color=INK2)
            b = tuple(t.get_window_extent(r).extents)
            c = clash(b, i) + 0.5 * k
            if best is None or c < best[0]:
                if best is not None:
                    best[1].remove()
                best = (c, t, b)
            else:
                t.remove()
        boxes.append(best[2])


def _chances_panel(ax, T, ch):
    x, y = 100 * T["ev_positioning"].values, 100 * T["shots_per_possession"].values
    b = np.polyfit(x, y, 1)
    xx = np.linspace(x.min(), x.max(), 2)
    ax.axhline(100 * ch["shots_per_possession"], color=INK2, lw=0.8, alpha=0.6)
    lg = ax.text(x.max(), 100 * ch["shots_per_possession"] + 0.25, "league", fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.plot(xx, np.polyval(b, xx), color=INK2, lw=1, ls=(0, (4, 3)))
    _dot(ax, x, y, EVENTS)
    s = ch["season"]
    lo, hi = s["ev_positioning"]["pearson_ci90"]
    box = ax.text(0.97, 0.97, f"{ch['teams']} defences, {ch['shots']} shots\nr = {s['ev_positioning']['pearson']:.2f} "
                  f"(90% {lo:.2f} to {hi:.2f})\ntracking version: r = {s['tr_positioning']['pearson']:.2f}\n"
                  f"raw stop rate: r = {s['ev_raw']['pearson']:.2f}", transform=ax.transAxes, va="top", ha="right",
                  fontsize=9)
    ax.set_xlabel("from passes: stop rate minus expected (percentage points)")
    ax.set_ylabel("shots conceded per 100 opponent possessions")
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("d  Positioning and the chances a defence concedes", loc="left", fontweight="bold", fontsize=10.5)
    return ax, x, y, [box, lg]
