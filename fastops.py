"""Numba-compiled sequential operators (exact versions of repair / prune /
ant construction). CSR arrays: (ip, ix) tests->modules; CSC arrays: (jp, jx)
modules->tests."""
import numpy as np
from numba import njit


@njit(cache=True)
def coverage(x, ip, ix, m):
    cov = np.zeros(m, np.int32)
    for i in range(x.size):
        if x[i]:
            for k in range(ip[i], ip[i + 1]):
                cov[ix[k]] += 1
    return cov


@njit(cache=True)
def repair(x, ip, ix, jp, jx, t, order):
    """Greedy repair. Visit modules in `order`; for each uncovered module add
    the covering test that covers most uncovered modules (ties: cheaper)."""
    m = jp.size - 1
    cov = coverage(x, ip, ix, m)
    for jj in range(order.size):
        j = order[jj]
        if cov[j] > 0:
            continue
        best, bg, bt = -1, -1, 1e18
        for kk in range(jp[j], jp[j + 1]):
            i = jx[kk]
            g = 0
            for k in range(ip[i], ip[i + 1]):
                if cov[ix[k]] == 0:
                    g += 1
            if g > bg or (g == bg and t[i] < bt):
                best, bg, bt = i, g, t[i]
        x[best] = True
        for k in range(ip[best], ip[best + 1]):
            cov[ix[k]] += 1
    return x


@njit(cache=True)
def repair_ratio(x, ip, ix, jp, jx, c, order):
    """Weighted repair: for each uncovered module add the covering column with
    the largest (uncovered rows covered) / cost ratio (Chvatal's rule)."""
    m = jp.size - 1
    cov = coverage(x, ip, ix, m)
    for jj in range(order.size):
        j = order[jj]
        if cov[j] > 0:
            continue
        best, bs = -1, -1.0
        for kk in range(jp[j], jp[j + 1]):
            i = jx[kk]
            g = 0
            for k in range(ip[i], ip[i + 1]):
                if cov[ix[k]] == 0:
                    g += 1
            s = g / c[i]
            if s > bs:
                best, bs = i, s
        x[best] = True
        for k in range(ip[best], ip[best + 1]):
            cov[ix[k]] += 1
    return x


@njit(cache=True)
def prune(x, ip, ix, m, order):
    """Reverse-delete: visit tests in `order` (highest priority first) and drop
    a selected test if every module it covers is covered by another test.
    Result is a minimal cover (no test can be removed)."""
    cov = coverage(x, ip, ix, m)
    for ii in range(order.size):
        i = order[ii]
        if not x[i]:
            continue
        ok = True
        for k in range(ip[i], ip[i + 1]):
            if cov[ix[k]] < 2:
                ok = False
                break
        if ok:
            x[i] = False
            for k in range(ip[i], ip[i + 1]):
                cov[ix[k]] -= 1
    return x


@njit(cache=True)
def ant_construct(w, t, ip, ix, jp, jx, order, rnd, beta):
    """Module-driven ant: for every still-uncovered module (in `order`) pick a
    covering test with prob. proportional to w_i * (gain_i / t_i)^beta, where
    w_i = tau_i^alpha and gain_i = modules newly covered by test i."""
    n = ip.size - 1
    m = jp.size - 1
    x = np.zeros(n, np.bool_)
    cov = np.zeros(m, np.int32)
    buf = np.empty(n, np.float64)
    r = 0
    for jj in range(order.size):
        j = order[jj]
        if cov[j] > 0:
            continue
        s = 0.0
        c = 0
        for kk in range(jp[j], jp[j + 1]):
            i = jx[kk]
            g = 0
            for k in range(ip[i], ip[i + 1]):
                if cov[ix[k]] == 0:
                    g += 1
            v = w[i] * (g / t[i]) ** beta
            s += v
            buf[c] = s
            c += 1
        thr = rnd[r] * s
        r += 1
        pick = 0
        while pick < c - 1 and buf[pick] < thr:
            pick += 1
        i = jx[jp[j] + pick]
        x[i] = True
        for k in range(ip[i], ip[i + 1]):
            cov[ix[k]] += 1
    return x
