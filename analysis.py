"""Statistics, tables and figures from results/runs.csv.

Outputs (results/):
  T1_instances.csv        instance characteristics + ILP status
  T2_per_instance.csv     mean (sd) reduction per algorithm per instance
  T3_summary.csv          per algorithm & density: reduction, gap, FDL, runtime, Friedman rank
  T4_factorial_anova.csv  gap ~ engine x GS x RP (+ instance block), partial eta^2
  T5_proposed_vs.csv      proposed vs every other algorithm: W/T/L, median A12
  T6_runtime_scaling.csv  empirical runtime exponent (log t ~ b log n) per algorithm
  T7_fdl.csv              reduction vs fault-detection loss (Spearman)
  friedman.txt            Friedman test + Nemenyi critical difference
  fig_*.png               figures (300 dpi)
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import datagen
from run_experiments import DENSITY, instance_seed

OUT = "results"
PROPOSED = "GA+RP"
ENG_COL = {"GA": "#2a78d6", "BPSO": "#eb6834", "ACO": "#1baf7a"}
HEUR_COL = {"Greedy": "#9a9a94", "Greedy+Prune": "#6b6b66", "HGS": "#3d3d3a", "ILP": "#000000"}
VAR_STYLE = {"": ("o", ":"), "+GS": ("s", "-."), "+RP": ("^", "--"), "+GS+RP": ("D", "-")}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8a85", "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def engine_of(a):
    for e in ("BPSO", "GA", "ACO"):
        if a.startswith(e):
            return e, a[len(e):]
    return None, None


def a12(x, y):
    """Vargha-Delaney A12: P(X > Y) + 0.5 P(X = Y). Here X,Y = reduction %."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).mean()
    eq = (x[:, None] == y[None, :]).mean()
    return gt + 0.5 * eq


def main():
    df = pd.read_csv(os.path.join(OUT, "runs.csv"))
    df["instance"] = df.density + "-" + df["size"].astype(str) + "-" + (df.redundancy * 100).round().astype(int).astype(str)
    best = df.groupby("instance").selected.min().rename("best")
    df = df.join(best, on="instance")
    df["gap"] = 100 * (df.selected - df.best) / df.best
    df[["engine", "variant"]] = df.algorithm.apply(lambda a: pd.Series(engine_of(a)))
    algs_stoch = [a for a in df.algorithm.unique() if engine_of(a)[0]]
    order = (["ILP", "HGS", "Greedy+Prune", "Greedy"] +
             [e + v for e in ("GA", "BPSO", "ACO") for v in ("", "+GS", "+RP", "+GS+RP")])
    order = [a for a in order if a in df.algorithm.unique()]

    # ---------- T1 instances ----------
    rows = []
    hist = [json.loads(l) for l in open(os.path.join(OUT, "history.jsonl"))]
    ilp_info = {tuple(h["key"][:3]): h["hist"] for h in hist if h["key"][3] == "ILP"}
    for (d, n, r), g in df.groupby(["density", "size", "redundancy"]):
        inst = datagen.generate(n, r, seed=instance_seed(d, n, r), extra_mean=DENSITY[d])
        info = datagen.describe(inst)
        il = ilp_info.get((d, n, r), {})
        ilp_row = g[g.algorithm == "ILP"].iloc[0]
        rows.append(dict(density=d, size=n, redundancy=r, modules=info["modules"],
                         mods_per_test=round(info["mods_per_test"], 2),
                         tests_per_module=round(info["tests_per_module"], 2),
                         faults=info["faults"], ilp_selected=int(ilp_row.selected),
                         ilp_time=round(ilp_row.runtime, 1),
                         ilp_optimal=il.get("status") == 0,
                         ilp_bound=None if il.get("bound") is None else round(il["bound"], 1),
                         best_known=int(g.best.iloc[0])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "T1_instances.csv"), index=False)

    # ---------- T2 per instance ----------
    agg = df.groupby(["instance", "algorithm"]).reduction.agg(["mean", "std"])
    t2 = (agg["mean"].round(2).astype(str) + " (" + agg["std"].fillna(0).round(2).astype(str) + ")").unstack()
    t2[order].to_csv(os.path.join(OUT, "T2_per_instance.csv"))

    # ---------- Friedman / ranks on mean gap per instance ----------
    mg = df.groupby(["instance", "algorithm"]).gap.mean().unstack()[order]
    ranks = mg.rank(axis=1, method="average")
    fr = stats.friedmanchisquare(*[mg[a] for a in order])
    k, N = len(order), len(mg)
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    with open(os.path.join(OUT, "friedman.txt"), "w") as f:
        f.write(f"Friedman chi2={fr.statistic:.2f}, p={fr.pvalue:.3g}, k={k}, N={N}\n")
        f.write(f"Nemenyi critical difference (alpha=.05) = {cd:.2f}\n\nMean ranks:\n")
        f.write(ranks.mean().sort_values().round(2).to_string())

    # ---------- T3 summary ----------
    t3 = df.groupby(["density", "algorithm"]).agg(
        reduction=("reduction", "mean"), gap=("gap", "mean"),
        time_reduction=("time_reduction", "mean"), fdl=("fdl", "mean"),
        runtime=("runtime", "mean")).round(3).reset_index()
    rk = {d: ranks[[i.startswith(d) for i in ranks.index]].mean() for d in DENSITY}
    t3["mean_rank"] = [round(rk[d][a], 2) for d, a in zip(t3.density, t3.algorithm)]
    t3["algorithm"] = pd.Categorical(t3.algorithm, order)
    t3.sort_values(["density", "algorithm"]).to_csv(os.path.join(OUT, "T3_summary.csv"), index=False)

    # ---------- T4 factorial ANOVA ----------
    st = df[df.engine.notna()].copy()
    st["GS"] = st.variant.str.contains("GS").astype(int)
    st["RP"] = st.variant.str.contains("RP").astype(int)
    model = smf.ols("gap ~ C(engine) * C(GS) * C(RP) + C(instance)", data=st).fit()
    an = anova_lm(model, typ=2)
    ss_res = an.loc["Residual", "sum_sq"]
    an["partial_eta2"] = an.sum_sq / (an.sum_sq + ss_res)
    an.loc["Residual", "partial_eta2"] = np.nan
    an.round(4).to_csv(os.path.join(OUT, "T4_factorial_anova.csv"))
    # same model restricted to the RP variants (which engine is best given RP?)
    rp = st[st.RP == 1]
    an2 = anova_lm(smf.ols("gap ~ C(engine) * C(GS) + C(instance)", data=rp).fit(), typ=2)
    an2["partial_eta2"] = an2.sum_sq / (an2.sum_sq + an2.loc["Residual", "sum_sq"])
    an2.round(4).to_csv(os.path.join(OUT, "T4b_anova_RP_variants.csv"))

    # ---------- T5 proposed vs others ----------
    res = []
    for other in order:
        if other == PROPOSED:
            continue
        w = t = l = 0
        a12s = []
        for inst, g in df.groupby("instance"):
            x = g[g.algorithm == PROPOSED].reduction.values
            y = g[g.algorithm == other].reduction.values
            if len(y) == 1:                         # deterministic: one-sample test
                p = stats.wilcoxon(x - y[0]).pvalue if np.any(x != y[0]) else 1.0
            else:
                p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
            A = a12(x, y)
            a12s.append(A)
            if p < 0.05 and A > 0.5:
                w += 1
            elif p < 0.05 and A < 0.5:
                l += 1
            else:
                t += 1
        res.append(dict(versus=other, wins=w, ties=t, losses=l,
                        median_A12=round(float(np.median(a12s)), 3),
                        min_A12=round(float(np.min(a12s)), 3)))
    pd.DataFrame(res).to_csv(os.path.join(OUT, "T5_proposed_vs.csv"), index=False)

    # ---------- T6 runtime scaling ----------
    rs = []
    for (d, a), g in df.groupby(["density", "algorithm"]):
        m = g.groupby("size").runtime.mean()
        b, c = np.polyfit(np.log(m.index), np.log(m.values), 1)
        rs.append(dict(density=d, algorithm=a, t1000=round(m.get(1000, np.nan), 3),
                       t3000=round(m.get(3000, np.nan), 3), t5000=round(m.get(5000, np.nan), 3),
                       exponent=round(b, 2)))
    pd.DataFrame(rs).to_csv(os.path.join(OUT, "T6_runtime_scaling.csv"), index=False)
    # two-way ANOVA (algorithm x size) on runtime, as in the original study
    sub = df[df.algorithm.isin(["GA", "BPSO", "ACO", PROPOSED])]
    extra = "".join(f" + C({c})" for c in ("density", "redundancy") if sub[c].nunique() > 1)
    an3 = anova_lm(smf.ols("runtime ~ C(algorithm) * C(size)" + extra, data=sub).fit(), typ=2)
    an3["partial_eta2"] = an3.sum_sq / (an3.sum_sq + an3.loc["Residual", "sum_sq"])
    an3.round(4).to_csv(os.path.join(OUT, "T6b_runtime_anova.csv"))

    # ---------- T7 FDL ----------
    f7 = []
    for d, g in df.groupby("density"):
        rho, p = stats.spearmanr(g.reduction, g.fdl)
        f7.append(dict(density=d, scope="all runs", spearman_rho=round(rho, 3), p=p))
    for inst, g in df[df.engine.notna()].groupby("instance"):
        rho, p = stats.spearmanr(g.reduction, g.fdl)
        f7.append(dict(density=inst, scope="within instance", spearman_rho=round(rho, 3), p=p))
    pd.DataFrame(f7).to_csv(os.path.join(OUT, "T7_fdl.csv"), index=False)

    figures(df, order, hist, ranks, cd)
    print("analysis written to", OUT)


def figures(df, order, hist, ranks, cd):
    DENS = [d for d in DENSITY if d in set(df.density)]
    sizes = sorted(df["size"].unique())
    # Fig A: reduction vs size per density (engines w/ full hybrid + std, heuristics)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
    for ax, d in zip(axs, DENS):
        g = df[df.density == d].groupby(["algorithm", "size"]).reduction.mean().unstack()
        for a in ["ILP", "HGS", "Greedy+Prune"]:
            ax.plot(sizes, g.loc[a], color=HEUR_COL[a], lw=1.5, ls="--" if a != "ILP" else "-",
                    marker="x", ms=5, label=a)
        for e, c in ENG_COL.items():
            for v in ("", "+GS+RP"):
                mk, ls = VAR_STYLE[v]
                ax.plot(sizes, g.loc[e + v], color=c, lw=2 if v else 1.2, ls=ls, marker=mk, ms=5,
                        label=e + v)
        ax.set_title(f"{d} coverage", fontsize=9)
        ax.set_xlabel("Test suite size")
        ax.set_xticks(sizes)
    axs[0].set_ylabel("Reduction (%)  [mean over redundancy levels]")
    axs[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig_reduction_vs_size.png"))
    plt.close(fig)

    # Fig B: runtime vs size (log), same algorithms
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, d in zip(axs, DENS):
        g = df[df.density == d].groupby(["algorithm", "size"]).runtime.mean().unstack()
        for a in ["ILP", "HGS", "Greedy+Prune"]:
            ax.plot(sizes, g.loc[a], color=HEUR_COL[a], lw=1.5, ls="--" if a != "ILP" else "-", marker="x", ms=5, label=a)
        for e, c in ENG_COL.items():
            for v in ("", "+GS+RP"):
                mk, ls = VAR_STYLE[v]
                ax.plot(sizes, g.loc[e + v], color=c, lw=2 if v else 1.2, ls=ls, marker=mk, ms=5, label=e + v)
        ax.set_yscale("log")
        ax.set_title(f"{d} coverage", fontsize=9)
        ax.set_xlabel("Test suite size")
        ax.set_xticks(sizes)
    axs[0].set_ylabel("Runtime (s, log scale)")
    axs[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig_runtime_vs_size.png"))
    plt.close(fig)

    # Fig C: factorial interaction (mean gap) per engine
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
    for ax, d in zip(axs, DENS):
        g = df[(df.density == d) & df.engine.notna()].groupby("algorithm").gap.mean()
        xs = np.arange(4)
        labels = ["standard", "+GS", "+RP", "+GS+RP"]
        for e, c in ENG_COL.items():
            ys = [g[e + v] for v in ("", "+GS", "+RP", "+GS+RP")]
            ax.plot(xs, ys, color=c, lw=2, marker="o", ms=6, label=e)
        for a in ["HGS", "Greedy+Prune"]:
            hv = df[(df.density == d) & (df.algorithm == a)].gap.mean()
            ax.axhline(hv, color=HEUR_COL[a], lw=1, ls="--" if a == "HGS" else ":", label=a)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(bottom=0)
        ax.set_xticks(xs, labels)
        ax.set_title(f"{d} coverage", fontsize=9)
    axs[0].set_ylabel("Gap to best known (%, symlog)")
    axs[0].legend(fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig_factorial_gap.png"))
    plt.close(fig)

    # Fig D: boxplots of gap, largest dense instance, hybrids + heuristics
    inst = "dense-5000-30"
    g = df[df.instance == inst]
    algs = ["GA+RP", "GA+GS+RP", "BPSO+RP", "BPSO+GS+RP", "ACO+RP", "ACO+GS+RP"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    data = [g[g.algorithm == a].gap.values for a in algs]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color="#1a1a19"))
    for patch, a in zip(bp["boxes"], algs):
        patch.set_facecolor(ENG_COL[engine_of(a)[0]])
        patch.set_alpha(0.75 if "GS" in a else 0.35)
    for a, ls in [("HGS", "--"), ("Greedy+Prune", ":"), ("ILP", "-")]:
        hv = g[g.algorithm == a].gap.mean()
        ax.axhline(hv, color=HEUR_COL[a], lw=1, ls=ls, label=f"{a}")
    ax.set_xticks(range(1, len(algs) + 1), algs, rotation=20)
    ax.set_ylabel("Gap to best known (%)")
    ax.set_title(f"Distribution over 30 runs, {inst}", fontsize=9)
    ax.legend(fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig_box_largest.png"))
    plt.close(fig)

    # Fig E: convergence on largest dense instance
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    key = ["dense", 5000, 0.3]
    bk = df[df.instance == inst].best.iloc[0]
    for h in hist:
        if h["key"][:3] == key and h["key"][3] in ENG_COL.keys() | {e + "+GS+RP" for e in ENG_COL} | {e + "+RP" for e in ENG_COL}:
            a = h["key"][3]
            e, v = engine_of(a)
            if not h["hist"]:
                continue
            ev, fv = zip(*h["hist"])
            gap = 100 * (np.floor(np.array(fv)) - bk) / bk
            mk, ls = VAR_STYLE[v]
            ax.plot(ev, gap, color=ENG_COL[e], ls=ls, lw=1.6, label=a)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Best-so-far gap (%, symlog)")
    ax.set_title(f"Convergence (run 1), {inst}", fontsize=9)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig_convergence.png"))
    plt.close(fig)

    # Fig F: reduction vs FDL
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, d in zip(axs, DENS):
        g = df[df.density == d]
        for e, c in ENG_COL.items():
            s = g[g.engine == e]
            ax.scatter(s.reduction, s.fdl, s=6, color=c, alpha=0.4, label=e, edgecolors="none")
        for a in ["HGS", "ILP"]:
            s = g[g.algorithm == a]
            ax.scatter(s.reduction, s.fdl, s=22, color=HEUR_COL[a], marker="x", label=a)
        ax.set_xlabel("Reduction (%)")
        ax.set_title(f"{d} coverage", fontsize=9)
    axs[0].set_ylabel("Fault detection loss (%)")
    axs[1].legend(fontsize=7.5, markerscale=2)
    fig.savefig(os.path.join(OUT, "fig_fdl_vs_reduction.png"))
    plt.close(fig)

    # Fig G: mean ranks (Friedman) with Nemenyi CD
    mr = ranks.mean().sort_values()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    cols = [ENG_COL.get(engine_of(a)[0], HEUR_COL.get(a, "#555")) for a in mr.index]
    ax.barh(range(len(mr)), mr.values, color=cols, height=0.6)
    ax.set_yticks(range(len(mr)), mr.index, fontsize=7.5)
    ax.invert_yaxis()
    best = mr.iloc[0]
    ax.axvline(best + cd, color="#3d3d3a", ls="--", lw=1)
    ax.text(best + cd, -0.9, f" best + CD ({cd:.2f})", fontsize=7, va="bottom")
    ax.set_xlabel("Mean Friedman rank over 18 instances (lower is better)")
    fig.savefig(os.path.join(OUT, "fig_ranks.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
