"""Load the real T-MIS test suite (Kaggle: zumarkhalid/testcase-data-set-of-an-mis-system-with-priority).
Rows = test cases (B_Req); column FP lists the T-mis items each test covers;
Time = execution time. Converted to the same instance format as datagen.py.
Real fault data is not available, so fault detection loss is not reported for T-MIS
(F is set to the coverage matrix, i.e. one 'fault' per covered item)."""
import re, numpy as np, pandas as pd, scipy.sparse as sp

def load(path="tmis_raw/Test_Project_MIS.csv"):
    d = pd.read_csv(path, encoding="utf-8-sig")
    items = [[int(x) for x in re.findall(r"T-mis-\s*(\d+)", s)] for s in d.FP.astype(str)]
    ids = sorted({i for row in items for i in row})
    col = {v: k for k, v in enumerate(ids)}
    r = np.repeat(np.arange(len(d)), [len(x) for x in items])
    c = np.array([col[i] for row in items for i in row])
    C = sp.csr_matrix((np.ones(len(r), np.int8), (r, c)), shape=(len(d), len(ids)))
    C.sum_duplicates(); C.data[:] = 1
    keep = np.diff(C.indptr) > 0                      # drop tests covering nothing
    C = C[keep].tocsr(); d = d[keep].reset_index(drop=True)
    # one malformed entry in the source ("1..5", B_Req 686) is read as 1.5
    t = pd.to_numeric(d.Time.astype(str).str.replace("..", ".", regex=False)).values.astype(float)
    return dict(C=C, t=t, F=C.copy(), n=C.shape[0], m=C.shape[1], r=np.nan, seed=0,
                is_redundant=None, meta=d)

if __name__ == "__main__":
    inst = load(); C = inst["C"]
    cnt = np.diff(C.tocsc().indptr)
    print("tests", C.shape[0], "items", C.shape[1], "nnz", C.nnz,
          "items/test %.2f" % (C.nnz / C.shape[0]), "tests/item %.2f" % cnt.mean(),
          "items covered once", int((cnt == 1).sum()), "time range", inst["t"].min(), inst["t"].max())
    # exact duplicates of coverage rows
    rows = {tuple(C.indices[C.indptr[i]:C.indptr[i+1]]) for i in range(C.shape[0])}
    print("distinct coverage rows", len(rows))
