"""Analysis of the OR-Library benchmark (results/orlib_runs.csv).
Reference value per instance: ILP optimum if proven within the time limit, otherwise the
best cost found by any method (including the ILP incumbent).
Outputs: results/T9_orlib_summary.csv, T9b_orlib_instances.csv, T9c_orlib_anova.csv, orlib_friedman.txt"""
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from analysis import engine_of

R = "results/"
d = pd.read_csv(R + "orlib_runs.csv")
ilp = d[d.algorithm == "ILP"].set_index("instance")
best = d.groupby("instance").cost.min()
opt = ilp.status.astype(float) == 0
ref = best.copy()
ref[opt[opt].index] = ilp.cost[opt]
d = d.join(ref.rename("ref"), on="instance")
d["gap"] = 100 * (d.cost - d.ref) / d.ref
d["hit"] = d.cost <= d.ref + 1e-9
fam = {"4": "4–6", "5": "4–6", "6": "4–6", "A": "A–E", "B": "A–E", "C": "A–E", "D": "A–E", "E": "A–E",
       "NRE": "NRE–NRH", "NRF": "NRE–NRH", "NRG": "NRE–NRH", "NRH": "NRE–NRH"}
d["family"] = d.group.astype(str).map(fam)

inst = pd.DataFrame({"ref": ref, "ilp_cost": ilp.cost, "ilp_optimal": opt, "ilp_time": ilp.runtime.round(1),
                     "ilp_bound": ilp.bound})
inst.to_csv(R + "T9b_orlib_instances.csv")

mg = d.groupby(["instance", "algorithm"]).gap.mean().unstack()
ranks = mg.rank(axis=1).mean().sort_values()
fr = stats.friedmanchisquare(*[mg[a] for a in mg.columns])
k, N = mg.shape[1], mg.shape[0]
cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
with open(R + "orlib_friedman.txt", "w", encoding="utf-8") as f:
    f.write(f"Friedman chi2={fr.statistic:.2f}, p={fr.pvalue:.3g}, k={k}, N={N}, CD={cd:.2f}\n")
    f.write(f"ILP optimal on {int(opt.sum())} of {len(opt)} instances\n\nMean ranks:\n")
    f.write(ranks.round(2).to_string())

rows = []
for a in ranks.index:
    g = d[d.algorithm == a]
    r = {"algorithm": a}
    for fm in ["4–6", "A–E", "NRE–NRH"]:
        r[f"gap_{fm}"] = round(g[g.family == fm].gap.mean(), 2)
    r["hits_%"] = round(100 * g.hit.mean(), 1)
    r["runtime"] = round(g.runtime.mean(), 2)
    r["mean_rank"] = round(ranks[a], 2)
    rows.append(r)
pd.DataFrame(rows).to_csv(R + "T9_orlib_summary.csv", index=False)

st = d[d.algorithm.apply(lambda a: engine_of(a)[0] is not None)].copy()
st[["engine", "variant"]] = st.algorithm.apply(lambda a: pd.Series(engine_of(a)))
st["GS"] = st.variant.str.contains("GS").astype(int)
st["RP"] = st.variant.str.contains("RP").astype(int)
an = anova_lm(smf.ols("np.log1p(gap) ~ C(engine) * C(GS) * C(RP) + C(instance)", data=st).fit(), typ=2)
an["partial_eta2"] = an.sum_sq / (an.sum_sq + an.loc["Residual", "sum_sq"])
an.round(4).to_csv(R + "T9c_orlib_anova.csv")
rp = st[st.RP == 1]
an2 = anova_lm(smf.ols("gap ~ C(engine) * C(GS) + C(instance)", data=rp).fit(), typ=2)
an2["partial_eta2"] = an2.sum_sq / (an2.sum_sq + an2.loc["Residual", "sum_sq"])
an2.round(4).to_csv(R + "T9d_orlib_anova_RP.csv")
print(open(R + "orlib_friedman.txt", encoding="utf-8").read())
print(pd.DataFrame(rows).to_string(index=False))
print(an.round(3)); print(an2.round(3))
