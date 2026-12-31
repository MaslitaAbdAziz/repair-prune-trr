"""Load Beasley's OR-Library set-covering instances (scp*.txt) as weighted
set-cover problems. In test-suite terms: columns = tests (with a cost),
rows = requirements (modules) that must each be covered at least once.

Format: m n / n column costs / for each row: count, then the 1-based columns covering it.
Source: https://people.brunel.ac.uk/~mastjjb/jeb/orlib/scpinfo.html
"""
import os
import numpy as np
import scipy.sparse as sp

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orlib")

GROUPS = {"4": [f"scp4{i}" for i in range(1, 11)], "5": [f"scp5{i}" for i in range(1, 11)],
          "6": [f"scp6{i}" for i in range(1, 6)]}
for g in "abcde":
    GROUPS[g.upper()] = [f"scp{g}{i}" for i in range(1, 6)]
for g in ("nre", "nrf", "nrg", "nrh"):
    GROUPS[g.upper()] = [f"scp{g}{i}" for i in range(1, 6)]
ALL = [x for v in GROUPS.values() for x in v]
GROUP_OF = {x: g for g, v in GROUPS.items() for x in v}


def load(name):
    vals = np.array(open(os.path.join(DIR, name + ".txt")).read().split(), dtype=np.int64)
    m, n = int(vals[0]), int(vals[1])
    cost = vals[2:2 + n].astype(np.float64)
    pos = 2 + n
    rows, cols = [], []
    for i in range(m):
        k = int(vals[pos]); pos += 1
        cols.append(vals[pos:pos + k] - 1); rows.append(np.full(k, i)); pos += k
    r = np.concatenate(rows); c = np.concatenate(cols)
    C = sp.csr_matrix((np.ones(len(r), np.int8), (c, r)), shape=(n, m))   # tests x modules
    C.sum_duplicates(); C.data[:] = 1
    return dict(C=C, t=cost, F=C.copy(), n=n, m=m, weighted=True, name=name)


if __name__ == "__main__":
    for name in ALL:
        inst = load(name)
        C = inst["C"]
        print(name, "rows", inst["m"], "cols", inst["n"], "density %.1f%%" % (100 * C.nnz / (inst["m"] * inst["n"])),
              "cost range", int(inst["t"].min()), int(inst["t"].max()))
