
"""Extra experiments for Reviewer E. Uses the original algorithms.py unchanged."""
import numpy as np, algorithms as A, fastops as fo

def _fit(pb, X, w):                      # fitness with a chosen penalty weight w
    X = np.atleast_2d(X); cov = pb.coverage(X); pb.n_evals += X.shape[0]
    return X.sum(1) + (X @ pb.t) / pb.Ttot + w * (cov == 0).sum(1)

def _final(pb, x, rng, prune):
    x = pb.repair(x)
    return pb.prune(x, rng) if prune else x

def _init(pb, P, rng, p, mode):
    X = rng.random((P, pb.n)) < p
    if mode == "repair":
        X = np.array([pb.repair(x) for x in X])
    return X

def ga(pb, rng, budget=3000, p=0.5, pm=0.01, w=None, mode="pen", fprune=False, hist=None, P=50, pc=0.8, top=20):
    pb.n_evals = 0; w = pb.n if w is None else w
    X = _init(pb, P, rng, p, mode); fit = _fit(pb, X, w)
    while pb.n_evals + (P - 1) <= budget:
        o = np.argsort(fit); X, fit = X[o], fit[o]
        nxt = [X[0].copy()]
        for a, b in rng.integers(0, top, size=(P - 1, 2)):
            if rng.random() < pc:
                child = np.where(rng.random(pb.n) < 0.5, X[a], X[b])
            else:
                child = X[a].copy()
            child ^= rng.random(pb.n) < pm
            if mode == "repair":
                child = pb.repair(child)
            nxt.append(child)
        newX = np.array(nxt)
        fit = np.concatenate(([fit[0]], _fit(pb, newX[1:], w))); X = newX
        if hist is not None: hist.append((pb.n_evals, float(fit.min())))
    return _final(pb, X[int(np.argmin(fit))], rng, fprune)

def bpso(pb, rng, budget=3000, p=0.5, pm=None, w=None, mode="pen", fprune=False, hist=None,
         P=30, wi=0.7, c1=1.5, c2=1.0, vmax=4.0):
    pb.n_evals = 0; w = pb.n if w is None else w
    pm = 2.0 / pb.n if pm is None else pm
    X = _init(pb, P, rng, p, mode); V = np.zeros((P, pb.n)); fit = _fit(pb, X, w)
    pbest, pfit = X.copy(), fit.copy(); g = int(np.argmin(pfit)); gb, gf = pbest[g].copy(), pfit[g]
    while pb.n_evals + P <= budget:
        r1, r2 = rng.random((P, pb.n)), rng.random((P, pb.n)); Xf = X.astype(np.float64)
        V = wi * V + c1 * r1 * (pbest - Xf) + c2 * r2 * (gb[None, :] - Xf)
        np.clip(V, -vmax, vmax, out=V)
        X = X ^ (rng.random((P, pb.n)) < np.abs(np.tanh(V)))
        if pm > 0: X ^= rng.random((P, pb.n)) < pm
        if mode == "repair":
            X = np.array([pb.repair(x) for x in X])
        fit = _fit(pb, X, w); imp = fit < pfit
        pbest[imp], pfit[imp] = X[imp], fit[imp]; g = int(np.argmin(pfit))
        if pfit[g] < gf: gb, gf = pbest[g].copy(), pfit[g]
        if hist is not None: hist.append((pb.n_evals, float(gf)))
    return _final(pb, gb, rng, fprune)
