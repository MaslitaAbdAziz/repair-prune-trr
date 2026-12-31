"""Algorithms for test redundancy reduction (TRR) as a weighted set-cover problem.

Objective (minimised by every algorithm, identical for all):
    f(x) = |S| + T(S)/T_total + n * uncovered(x)
i.e. the number of selected tests dominates, total execution time breaks ties,
and any infeasible solution is worse than any feasible one.

Families
--------
Deterministic heuristics : Greedy, Greedy+Prune, HGS
Standard metaheuristics  : GA, BPSO (S-shaped), ACO           (no problem knowledge)
Hybrid  metaheuristics   : GA-GR, ACO-GR, GR-BPSO (proposed)  (greedy seed + repair/prune)
Ablations of GR-BPSO     : GR-BPSO-noSeed, GR-BPSO-noRP, GR-BPSO-S

Every stochastic algorithm receives the same budget of fitness evaluations.
"""
from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sp
import fastops as fo


# --------------------------------------------------------------------------
# Problem wrapper and shared operators
# --------------------------------------------------------------------------
class Problem:
    def __init__(self, inst):
        C = inst["C"].tocsr().astype(np.float32)
        C.sort_indices()
        self.C = C                                  # tests x modules
        self.CT = C.T.tocsr()                       # modules x tests
        self.CSC = C.tocsc()
        self.CSC.sort_indices()
        self.t = np.asarray(inst["t"], dtype=np.float64)
        self.F = inst["F"].tocsr().astype(np.float32)
        self.n, self.m = C.shape
        self.Ttot = self.t.sum()
        self.deg = np.diff(C.indptr)                # modules per test
        self.row_of_nz = np.repeat(np.arange(self.n), self.deg)
        self.col_starts = self.CSC.indptr[:-1]
        self.ip = C.indptr.astype(np.int64); self.ix = C.indices.astype(np.int64)
        self.jp = self.CSC.indptr.astype(np.int64); self.jx = self.CSC.indices.astype(np.int64)
        # weighted=True: classical weighted set cover (OR-Library); t holds the
        # column costs and the objective is the total cost of the cover.
        self.weighted = bool(inst.get("weighted", False))
        self.n_evals = 0

    # ---- evaluation ------------------------------------------------------
    def coverage(self, X):
        """X: (P, n) bool -> (P, m) coverage counts."""
        return np.asarray((self.CT @ X.T.astype(np.float32)).T)

    def fitness(self, X, cov=None):
        X = np.atleast_2d(X)
        if cov is None:
            cov = self.coverage(X)
        self.n_evals += X.shape[0]
        unc = (cov == 0).sum(1)
        if self.weighted:
            return (X @ self.t) + self.Ttot * unc
        return X.sum(1) + (X @ self.t) / self.Ttot + self.n * unc

    # ---- repair / prune (exact sequential versions, numba) ---------------
    def repair(self, x, rng=None):
        """Cover every uncovered module with the test that covers most
        uncovered modules (modules visited in random order)."""
        order = (rng.permutation(self.m) if rng is not None
                 else np.arange(self.m)).astype(np.int64)
        if self.weighted:
            return fo.repair_ratio(x.copy(), self.ip, self.ix, self.jp, self.jx, self.t, order)
        return fo.repair(x.copy(), self.ip, self.ix, self.jp, self.jx, self.t, order)

    def prune(self, x, rng):
        """Reverse-delete redundant tests; expensive tests are tried first
        (priority = time x U(0.5,1.5), the noise gives diversity)."""
        pr = self.t * rng.uniform(0.5, 1.5, self.n)
        order = np.argsort(-pr).astype(np.int64)
        return fo.prune(x.copy(), self.ip, self.ix, self.m, order)

    def repair_prune(self, x, rng):
        return self.prune(self.repair(x), rng)

    # ---- reporting -------------------------------------------------------
    def report(self, x):
        cov = np.asarray(self.CT @ x.astype(np.float32)).ravel()
        det = np.asarray(self.F.T @ x.astype(np.float32)).ravel()
        k = int(x.sum())
        return dict(selected=k,
                    reduction=100.0 * (self.n - k) / self.n,
                    time_reduction=100.0 * (1 - self.t[x].sum() / self.Ttot),
                    coverage=100.0 * (cov > 0).mean(),
                    fdl=100.0 * (det == 0).mean(),
                    fitness=(self.t[x].sum() if self.weighted
                             else k + self.t[x].sum() / self.Ttot))


def _ranges(starts, lens):
    """Concatenate ranges [s, s+l) for vectors of starts/lengths."""
    tot = int(lens.sum())
    if tot == 0:
        return np.zeros(0, np.int64)
    offs = np.repeat(starts - np.concatenate(([0], np.cumsum(lens)[:-1])), lens)
    return np.arange(tot) + offs


# --------------------------------------------------------------------------
# Deterministic heuristics
# --------------------------------------------------------------------------
def greedy(pb: Problem):
    """Classic Chvatal greedy: repeatedly pick the test covering most
    uncovered modules (ties -> cheaper test)."""
    C, CSC = pb.C, pb.CSC
    gain = pb.deg.astype(np.float64).copy()
    covered = np.zeros(pb.m, bool)
    x = np.zeros(pb.n, bool)
    tie = 1e-6 * pb.t / pb.t.max()
    while not covered.all():
        if pb.weighted:                                   # Chvatal: max gain / cost
            i = int(np.argmax(np.where(gain > 0, gain, -np.inf) / pb.t))
        else:
            i = int(np.argmax(gain - tie))
        x[i] = True
        mods = C.indices[C.indptr[i]:C.indptr[i + 1]]
        new = mods[~covered[mods]]
        covered[new] = True
        if new.size:
            st = CSC.indptr[new]
            ln = CSC.indptr[new + 1] - st
            affected = CSC.indices[_ranges(st, ln)]
            np.subtract.at(gain, affected, 1.0)
        gain[i] = -np.inf
    return x


def hgs(pb: Problem):
    """Harrold-Gupta-Soffa (1993) heuristic. Requirements = modules; the
    candidate set of a module = tests covering it. Modules are processed by
    increasing cardinality; at each level the test occurring in most unmarked
    sets is picked (ties broken by looking at the next cardinality level)."""
    CSC, C = pb.CSC, pb.C
    card = np.diff(CSC.indptr)
    marked = np.zeros(pb.m, bool)
    x = np.zeros(pb.n, bool)
    maxc = card.max()

    def mark_test(i):
        x[i] = True
        marked[C.indices[C.indptr[i]:C.indptr[i + 1]]] = True

    for c in range(1, maxc + 1):
        while True:
            mods = np.flatnonzero((card == c) & ~marked)
            if mods.size == 0:
                break
            st = CSC.indptr[mods]
            tests = CSC.indices[_ranges(st, np.full(mods.size, c))]
            cnt = np.bincount(tests, minlength=pb.n).astype(np.float64)
            best = np.flatnonzero(cnt == cnt.max())
            lvl = c + 1
            while best.size > 1 and lvl <= maxc:          # tie-break
                m2 = np.flatnonzero((card == lvl) & ~marked)
                if m2.size:
                    t2 = CSC.indices[_ranges(CSC.indptr[m2], np.full(m2.size, lvl))]
                    c2 = np.bincount(t2, minlength=pb.n)[best]
                    best = best[c2 == c2.max()]
                lvl += 1
            mark_test(int(best[0]))
    return x


# --------------------------------------------------------------------------
# Initialisation helpers
# --------------------------------------------------------------------------
def _random_init(pb, P, rng, p=0.5):
    return rng.random((P, pb.n)) < p


def init_population(pb, P, rng, seed=False, use_rp=False):
    """Random Bernoulli(0.5) population. With use_rp every individual is
    repaired and pruned. With seed (greedy seeding, GS) individual 0 is
    replaced by the pruned greedy solution."""
    X = _random_init(pb, P, rng)
    if use_rp:
        X = np.array([pb.repair_prune(x, rng) for x in X])
    if seed:
        X[0] = pb.prune(greedy(pb), rng)
    return X


# --------------------------------------------------------------------------
# Binary PSO family
# --------------------------------------------------------------------------
def bpso(pb: Problem, rng, budget=3000, P=30, w=0.7, c1=1.5, c2=1.0,
         vmax=4.0, transfer="V", seed_greedy=False, use_rp=False,
         mutation=None, history=None):
    """Generic binary PSO.

    transfer='S' : x_i = 1 if rand < sigmoid(v_i)        (Kennedy & Eberhart 1997)
    transfer='V' : flip x_i if rand < |tanh(v_i)|         (Mirjalili & Lewis 2013)
    seed_greedy  : particle 0 = pruned greedy solution (greedy seeding, GS)
    use_rp       : apply repair + prune to every particle every iteration
    """
    pb.n_evals = 0
    if mutation is None:
        mutation = 2.0 / pb.n
    X = init_population(pb, P, rng, seed_greedy, use_rp)
    V = np.zeros((P, pb.n))
    fit = pb.fitness(X)
    pbest, pfit = X.copy(), fit.copy()
    g = int(np.argmin(pfit))
    gbest, gfit = pbest[g].copy(), pfit[g]
    while pb.n_evals + P <= budget:
        r1, r2 = rng.random((P, pb.n)), rng.random((P, pb.n))
        Xf = X.astype(np.float64)
        V = w * V + c1 * r1 * (pbest - Xf) + c2 * r2 * (gbest[None, :] - Xf)
        np.clip(V, -vmax, vmax, out=V)
        if transfer == "S":
            X = rng.random((P, pb.n)) < 1.0 / (1.0 + np.exp(-V))
        else:
            X = X ^ (rng.random((P, pb.n)) < np.abs(np.tanh(V)))
        if mutation > 0:
            X ^= rng.random((P, pb.n)) < mutation
        if use_rp:
            X = np.array([pb.repair_prune(x, rng) for x in X])
        fit = pb.fitness(X)
        imp = fit < pfit
        pbest[imp], pfit[imp] = X[imp], fit[imp]
        g = int(np.argmin(pfit))
        if pfit[g] < gfit:
            gbest, gfit = pbest[g].copy(), pfit[g]
        if history is not None:
            history.append((pb.n_evals, gfit))
    return pb.repair(gbest)          # guarantee full coverage of the output


# --------------------------------------------------------------------------
# Genetic algorithm family
# --------------------------------------------------------------------------
def ga(pb: Problem, rng, budget=3000, P=50, pc=0.8, pm=0.01, top=20,
       seed_greedy=False, use_rp=False, history=None):
    """Generational GA: truncation selection (parents from top-20), uniform
    crossover, bit-flip mutation, elitism of 1 (settings of the original study)."""
    pb.n_evals = 0
    X = init_population(pb, P, rng, seed_greedy, use_rp)
    fit = pb.fitness(X)
    while pb.n_evals + (P - 1) <= budget:
        order = np.argsort(fit)
        X, fit = X[order], fit[order]
        nxt = [X[0].copy()]
        pa = rng.integers(0, top, size=(P - 1, 2))
        for a, b in pa:
            if rng.random() < pc:
                mask = rng.random(pb.n) < 0.5
                child = np.where(mask, X[a], X[b])
            else:
                child = X[a].copy()
            child ^= rng.random(pb.n) < pm
            if use_rp:
                child = pb.repair_prune(child, rng)
            nxt.append(child)
        newX = np.array(nxt)
        newfit = np.concatenate(([fit[0]], pb.fitness(newX[1:])))
        X, fit = newX, newfit
        if history is not None:
            history.append((pb.n_evals, fit.min()))
    return pb.repair(X[int(np.argmin(fit))])


# --------------------------------------------------------------------------
# Ant colony optimisation family
# --------------------------------------------------------------------------
def aco(pb: Problem, rng, budget=3000, A=20, alpha=1.0, beta=2.0, rho=0.3,
        seed_greedy=False, use_rp=False, history=None):
    """Module-driven ACO for set cover (Ant System with elitist deposit).

    Each ant visits modules in its own random order; for every still-uncovered
    module it chooses one covering test with probability proportional to
    tau^alpha * eta^beta, eta = (uncovered modules the test would cover) / time
    (dynamic heuristic). Solutions are feasible by construction. seed_greedy deposits initial pheromone on the greedy
    solution; use_rp prunes each constructed solution.
    """
    pb.n_evals = 0
    tau = np.ones(pb.n)
    best, bfit = None, np.inf
    if seed_greedy:
        g = pb.prune(greedy(pb), rng)
        tau[g] += 1.0
        best, bfit = g, pb.fitness(g[None, :])[0]
    while pb.n_evals + A <= budget:
        w = tau ** alpha
        X = np.zeros((A, pb.n), bool)
        for a_ in range(A):
            order = rng.permutation(pb.m).astype(np.int64)
            X[a_] = fo.ant_construct(w, pb.t, pb.ip, pb.ix, pb.jp, pb.jx,
                                     order, rng.random(pb.m), beta)
        if use_rp:
            X = np.array([pb.prune(x, rng) for x in X])
        fit = pb.fitness(X)
        i = int(np.argmin(fit))
        if fit[i] < bfit:
            best, bfit = X[i].copy(), fit[i]
        tau *= (1 - rho)
        k_best = best.sum()
        for x, f in zip(X, fit):
            if pb.weighted:
                tau[x] += bfit / f                          # quality-scaled deposit (cost)
            else:
                tau[x] += k_best / x.sum()                  # quality-scaled deposit
        tau[best] += 1.0                                    # elitist deposit
        if history is not None:
            history.append((pb.n_evals, bfit))
    return pb.repair(best)


# --------------------------------------------------------------------------
# Exact optimum (lower bound / gap) via MILP (HiGHS)
# --------------------------------------------------------------------------
def exact(pb: Problem, time_limit=300):
    from scipy.optimize import milp, LinearConstraint, Bounds
    c = pb.t.copy() if pb.weighted else 1.0 + pb.t / pb.Ttot
    A = pb.CT                                       # modules x tests
    res = milp(c, constraints=LinearConstraint(A, lb=1, ub=np.inf),
               integrality=np.ones(pb.n), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, disp=False))
    x = res.x > 0.5 if res.x is not None else None
    bound = getattr(res, "mip_dual_bound", None)
    return x, res.status, bound


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
ENGINES = {
    "GA":   lambda pb, rng, B, gs, rp, h: ga(pb, rng, B, seed_greedy=gs, use_rp=rp, history=h),
    "BPSO": lambda pb, rng, B, gs, rp, h: bpso(pb, rng, B, seed_greedy=gs, use_rp=rp, history=h),
    "ACO":  lambda pb, rng, B, gs, rp, h: aco(pb, rng, B, seed_greedy=gs, use_rp=rp, history=h),
}
VARIANTS = {"": (False, False), "+GS": (True, False),
            "+RP": (False, True), "+GS+RP": (True, True)}
STOCHASTIC = {}
for _e, _f in ENGINES.items():
    for _v, (_gs, _rp) in VARIANTS.items():
        STOCHASTIC[_e + _v] = (lambda f, gs, rp: (lambda pb, rng, B, h=None: f(pb, rng, B, gs, rp, h)))(_f, _gs, _rp)
DETERMINISTIC = {
    "Greedy":       lambda pb, rng: greedy(pb),
    "Greedy+Prune": lambda pb, rng: pb.prune(greedy(pb), rng),
    "HGS":          lambda pb, rng: hgs(pb),
}
