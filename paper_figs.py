"""Column-width (3.4 in) figures for the two-column manuscript -> ../revision/figs."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from analysis import ENG_COL, HEUR_COL, VAR_STYLE, engine_of

OUT = os.path.join("..", "revision", "figs")
os.makedirs(OUT, exist_ok=True)
W = 3.4
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.5,
                     "axes.edgecolor": "#8a8a85", "legend.frameon": False, "lines.linewidth": 1.4,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})

df = pd.read_csv("results/runs.csv")
df["instance"] = df.density + "-" + df["size"].astype(str) + "-" + (df.redundancy * 100).round().astype(int).astype(str)
df = df.join(df.groupby("instance").selected.min().rename("best"), on="instance")
df["gap"] = 100 * (df.selected - df.best) / df.best
df[["engine", "variant"]] = df.algorithm.apply(lambda a: pd.Series(engine_of(a)))
DENS = ["sparse", "dense"]
sizes = [1000, 3000, 5000]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


# ---- Fig 1: framework schematic ---------------------------------------------
fig, ax = plt.subplots(figsize=(W, 4.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 14.6); ax.axis("off")
def box(x, y, w, h, text, fc="#ffffff", ec="#3d3d3a", fs=5.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.2",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#3d3d3a", shrinkA=0, shrinkB=0))
X, BW = 0.1, 8.7
box(X, 13.3, BW, 1.0, "Input: coverage matrix C (tests × modules), times t", "#f3f3f1")
box(X, 11.5, BW, 1.2, "Initial population: random bit strings\n(+GS: one individual = pruned greedy cover)")
box(X, 9.2, BW, 1.7, "Engine variation operators\nGA: selection, uniform crossover, bit-flip\nBPSO: velocity update, V-shaped bit flip\nACO: pheromone-guided construction", "#eaf2fc")
ax.add_patch(FancyBboxPatch((X, 4.9), BW, 3.7, boxstyle="round,pad=0.05,rounding_size=0.2",
                            fc="#fdf3ee", ec="#eb6834", lw=1.0, ls="--"))
ax.text(X + BW / 2, 8.15, "Repair–Prune (RP), applied to every candidate", ha="center",
        fontsize=5.2, fontweight="bold", color="#9a3d17")
box(X + 0.3, 6.5, BW - 0.6, 1.25, "REPAIR: for each uncovered module, add\nthe covering test with the largest gain", fs=5.0)
box(X + 0.3, 5.1, BW - 0.6, 1.15, "PRUNE: drop a selected test if all its modules\nstay covered (expensive tests tried first)", fs=5.0)
box(X, 3.2, BW, 1.1, "Evaluate f(x) = |S| + T(S)/T_total\n(feasible, minimal cover)")
box(X, 1.6, BW, 1.0, "Update best solution\n(stop after 3,000 evaluations)")
box(X + 1.6, 0.1, BW - 3.2, 0.9, "Output: reduced suite, 100% coverage", "#e7f6ef")
cx = X + BW / 2
for y1, y2 in [(13.3, 12.7), (11.5, 10.9), (9.2, 8.6), (6.5, 6.25), (4.9, 4.3), (3.2, 2.6), (1.6, 1.0)]:
    arrow(cx, y1, cx, y2)
xr = X + BW + 0.45
ax.plot([X + BW, xr, xr], [2.1, 2.1, 10.05], color="#3d3d3a", lw=0.8)
arrow(xr, 10.05, X + BW, 10.05)
ax.text(xr + 0.12, 6.0, "next generation", rotation=90, va="center", fontsize=5.0)
save(fig, "fig1_framework.png")

# ---- Fig 2: ablation (factorial) --------------------------------------------
fig, axs = plt.subplots(2, 1, figsize=(W, 4.3), sharex=True)
for ax, d in zip(axs, DENS):
    g = df[(df.density == d) & df.engine.notna()].groupby("algorithm").gap.mean()
    xs = np.arange(4)
    for e, c in ENG_COL.items():
        ax.plot(xs, [g[e + v] for v in ("", "+GS", "+RP", "+GS+RP")], color=c, marker="o", ms=4, label=e)
    for a, ls in [("HGS", "--"), ("Greedy+Prune", ":")]:
        ax.axhline(df[(df.density == d) & (df.algorithm == a)].gap.mean(), color=HEUR_COL[a], lw=0.9, ls=ls, label=a)
    ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 1000)     # axis extended to 10^3 (was: bottom=0 only)
    ax.set_title(f"({'a' if d == 'sparse' else 'b'}) {d} coverage", fontsize=7, loc="left")
    ax.set_ylabel("Mean gap to best known (%)")
axs[1].set_xticks(np.arange(4), ["standard", "+GS", "+RP", "+GS+RP"])
axs[0].legend(fontsize=6, ncol=2, loc="upper right")
save(fig, "fig2_ablation.png")

# ---- Fig 3: Friedman ranks ---------------------------------------------------
order = df.algorithm.unique()
mg = df.groupby(["instance", "algorithm"]).gap.mean().unstack()
ranks = mg.rank(axis=1).mean().sort_values()
from scipy import stats
k, N = len(ranks), len(mg)
cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
fig, ax = plt.subplots(figsize=(W, 3.3))
cols = [ENG_COL.get(engine_of(a)[0], HEUR_COL.get(a, "#555")) for a in ranks.index]
ax.barh(range(k), ranks.values, color=cols, height=0.62)
for i, v in enumerate(ranks.values):
    ax.text(v + 0.15, i, f"{v:.2f}", va="center", fontsize=6)
ax.set_yticks(range(k), ranks.index, fontsize=6.4); ax.invert_yaxis()
ax.axvline(ranks.iloc[0] + cd, color="#3d3d3a", ls="--", lw=0.8)
ax.set_axisbelow(True)
ax.set_ylim(k - 0.4, -1.4)
ax.text(ranks.iloc[0] + cd + 0.1, -1.0, f"best + CD ({cd:.2f})", fontsize=6, va="center")
ax.set_xlabel("Mean Friedman rank over 18 instances (lower is better)")
ax.set_xlim(0, 17.5)
save(fig, "fig3_ranks.png")

# ---- Fig 4: box plot largest dense instance ---------------------------------
inst = "dense-5000-30"
g = df[df.instance == inst]
algs = ["GA+RP", "GA+GS+RP", "BPSO+RP", "BPSO+GS+RP", "ACO+RP", "ACO+GS+RP"]
fig, ax = plt.subplots(figsize=(W, 2.5))
bp = ax.boxplot([g[g.algorithm == a].gap.values for a in algs], widths=0.55, patch_artist=True,
                medianprops=dict(color="#1a1a19", lw=0.9), flierprops=dict(ms=3))
for patch, a in zip(bp["boxes"], algs):
    patch.set_facecolor(ENG_COL[engine_of(a)[0]]); patch.set_alpha(0.8 if "GS" in a else 0.4)
for a, ls in [("ILP", "-"), ("HGS", "--"), ("Greedy+Prune", ":")]:
    ax.axhline(g[g.algorithm == a].gap.mean(), color=HEUR_COL[a], lw=0.9, ls=ls, label=a + (" (120 s)" if a == "ILP" else ""))
ax.set_xticks(range(1, 7), algs, rotation=25, fontsize=6.2)
ax.set_ylabel("Gap to best known (%)")
ax.legend(fontsize=6, loc="upper left")
save(fig, "fig4_box_dense5000.png")

# ---- Fig 5: convergence --------------------------------------------------------
hist = [json.loads(l) for l in open("results/history.jsonl")]
bk = g.best.iloc[0]
fig, ax = plt.subplots(figsize=(W, 2.6))
for h in hist:
    if h["key"][:3] == ["dense", 5000, 0.3] and h["key"][3] in {"ACO", "GA+RP", "GA+GS+RP", "BPSO+RP", "BPSO+GS+RP", "ACO+RP", "ACO+GS+RP"} and h["hist"]:
        a = h["key"][3]; e, v = engine_of(a)
        ev, fv = zip(*h["hist"])
        mk, ls = VAR_STYLE[v]
        ax.plot(ev, 100 * (np.floor(fv) - bk) / bk, color=ENG_COL[e], ls=ls, lw=1.1, label=a)
ax.set_xlabel("Fitness evaluations"); ax.set_ylabel("Best-so-far gap (%)")
ax.set_ylim(0, 18)
ax.legend(fontsize=5.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
save(fig, "fig5_convergence.png")

# ---- Fig 6: runtime vs size ----------------------------------------------------
fig, axs = plt.subplots(2, 1, figsize=(W, 4.3), sharex=True)
show = [("ILP", None), ("HGS", None), ("Greedy+Prune", None), ("GA", ""), ("BPSO", ""), ("ACO", ""),
        ("GA+RP", "+RP"), ("BPSO+GS+RP", "+GS+RP"), ("ACO+GS+RP", "+GS+RP")]
for ax, d in zip(axs, DENS):
    m = df[df.density == d].groupby(["algorithm", "size"]).runtime.mean().unstack()
    for a, v in show:
        if v is None:
            ax.plot(sizes, m.loc[a], color=HEUR_COL[a], ls="-" if a == "ILP" else "--", marker="x", ms=4, label=a)
        else:
            mk, ls = VAR_STYLE[v]
            ax.plot(sizes, m.loc[a], color=ENG_COL[engine_of(a)[0]], ls=ls, marker=mk, ms=3.5, label=a)
    ax.set_yscale("log"); ax.set_ylabel("Runtime (s, log)")
    ax.set_title(f"({'a' if d == 'sparse' else 'b'}) {d} coverage", fontsize=7, loc="left")
axs[1].set_xticks(sizes); axs[1].set_xlabel("Test suite size")
axs[1].legend(fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
save(fig, "fig6_runtime.png")

# ---- Fig 7: reduction vs FDL ----------------------------------------------------
fig, axs = plt.subplots(2, 1, figsize=(W, 4.3))
for ax, d in zip(axs, DENS):
    s = df[df.density == d]
    for e, c in ENG_COL.items():
        q = s[s.engine == e]
        ax.scatter(q.reduction, q.fdl, s=3, color=c, alpha=0.35, edgecolors="none", label=e)
    for a, mk in [("HGS", "x"), ("ILP", "+")]:
        q = s[s.algorithm == a]
        ax.scatter(q.reduction, q.fdl, s=18, color=HEUR_COL[a], marker=mk, label=a, linewidths=0.9)
    ax.set_ylabel("Fault detection loss (%)")
    ax.set_title(f"({'a' if d == 'sparse' else 'b'}) {d} coverage", fontsize=7, loc="left")
for ax in axs:
    ax.set_xlabel("Reduction (%)")
axs[0].legend(fontsize=6, markerscale=2.5, loc="upper left")
fig.subplots_adjust(hspace=0.45)
save(fig, "fig7_fdl.png")
print("figures in", OUT)
