"""Synthetic test-suite generator for test redundancy reduction (TRR) experiments.

Each instance is a set-cover style problem:
  * C  : binary coverage matrix (tests x modules), stored as scipy CSR
  * t  : execution time of each test (seconds)
  * F  : binary fault-detection matrix (tests x seeded faults), CSR

Design (mirrors the T-MIS structure: one row per test, binary module columns,
an execution-time column):
  1. n_unique = round(n * (1 - r)) "unique" tests are generated. Every module
     is first assigned to one random unique test (guarantees full coverage and
     an exact suite size), then each test receives extra modules drawn from a
     skewed (Zipf-like) popularity distribution, so some modules are hot spots
     covered by many tests, as in real systems.
  2. n - n_unique redundant tests are added. Each copies the coverage of a
     random unique test; half of them keep only a random subset of it
     (subsumed tests). Times get +/-20% noise so they are never exact duplicates.
  3. Faults are seeded into random modules. A test that covers the faulty
     module detects the fault with probability p_detect, so covering a module
     does not guarantee detecting its faults. This lets us measure fault
     detection loss (FDL) of a reduced suite.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# Module counts follow the original study (Table 1 of the manuscript).
MODULES_FOR_SIZE = {1000: 2000, 3000: 4800, 5000: 8000}


def generate(n: int, r: float, m: int | None = None, seed: int = 0,
             extra_mean: float = 6.0, zipf_s: float = 1.1,
             fault_ratio: float = 0.25, p_detect: float = 0.6):
    rng = np.random.default_rng(seed)
    if m is None:
        m = MODULES_FOR_SIZE[n]
    n_unique = int(round(n * (1.0 - r)))
    n_red = n - n_unique

    # --- 1. unique tests -------------------------------------------------
    rows, cols = [], []
    owner = rng.integers(0, n_unique, size=m)          # each module -> one test
    rows.append(owner)
    cols.append(np.arange(m))
    pop = 1.0 / np.arange(1, m + 1) ** zipf_s          # skewed module popularity
    pop = pop[rng.permutation(m)]
    pop = 0.5 * pop / pop.sum() + 0.5 / m          # half skewed, half uniform
    pop /= pop.sum()
    n_extra = rng.poisson(extra_mean, size=n_unique)
    tot = int(n_extra.sum())
    rows.append(np.repeat(np.arange(n_unique), n_extra))
    cols.append(rng.choice(m, size=tot, p=pop))
    r_idx = np.concatenate(rows)
    c_idx = np.concatenate(cols)
    U = sp.csr_matrix((np.ones(len(r_idx), dtype=np.int8), (r_idx, c_idx)),
                      shape=(n_unique, m))
    U.data[:] = 1                                       # collapse duplicates
    U.sum_duplicates()
    U.data[:] = 1
    t_unique = rng.uniform(0.5, 5.0, size=n_unique)

    # --- 2. redundant tests ----------------------------------------------
    src = rng.integers(0, n_unique, size=n_red)
    red_rows, red_cols = [], []
    for k, s in enumerate(src):
        mods = U.indices[U.indptr[s]:U.indptr[s + 1]]
        if len(mods) > 1 and rng.random() < 0.5:        # subsumed test
            keep = rng.integers(1, len(mods))
            mods = rng.choice(mods, size=keep, replace=False)
        red_rows.append(np.full(len(mods), k))
        red_cols.append(mods)
    if n_red:
        R = sp.csr_matrix((np.ones(sum(map(len, red_cols)), dtype=np.int8),
                           (np.concatenate(red_rows), np.concatenate(red_cols))),
                          shape=(n_red, m))
        t_red = t_unique[src] * rng.uniform(0.8, 1.2, size=n_red)
        C = sp.vstack([U, R]).tocsr()
        t = np.concatenate([t_unique, t_red])
    else:
        C, t = U, t_unique

    perm = rng.permutation(n)                           # shuffle rows
    C = C[perm].tocsr()
    C.sort_indices()
    t = t[perm]
    is_redundant = np.zeros(n, bool)
    is_redundant[n_unique:] = True
    is_redundant = is_redundant[perm]

    # --- 3. seeded faults -------------------------------------------------
    n_faults = int(m * fault_ratio)
    fault_mod = rng.choice(m, size=n_faults, replace=False)
    CSC = C.tocsc()
    f_rows, f_cols = [], []
    for f, j in enumerate(fault_mod):
        tests = CSC.indices[CSC.indptr[j]:CSC.indptr[j + 1]]
        det = tests[rng.random(len(tests)) < p_detect]
        if len(det) == 0:                               # detectable by full suite
            det = tests[rng.integers(0, len(tests), size=1)]
        f_rows.append(det)
        f_cols.append(np.full(len(det), f))
    F = sp.csr_matrix((np.ones(sum(map(len, f_rows)), dtype=np.int8),
                       (np.concatenate(f_rows), np.concatenate(f_cols))),
                      shape=(n, n_faults))

    return dict(C=C.astype(np.int8), t=t, F=F, is_redundant=is_redundant,
                n=n, m=m, r=r, seed=seed)


def describe(inst) -> dict:
    C = inst["C"]
    col_cnt = np.diff(C.tocsc().indptr)
    return dict(tests=C.shape[0], modules=C.shape[1], r=inst["r"],
                nnz=C.nnz, mods_per_test=C.nnz / C.shape[0],
                tests_per_module=col_cnt.mean(),
                modules_covered_once=int((col_cnt == 1).sum()),
                faults=inst["F"].shape[1])


if __name__ == "__main__":
    for n in (1000, 3000, 5000):
        for r in (0.1, 0.2, 0.3):
            print(describe(generate(n, r, seed=1)))
