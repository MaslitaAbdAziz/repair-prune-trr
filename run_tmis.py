"""All algorithms on the real T-MIS suite (same budget/runs as the synthetic grid)."""
import csv, json, os, time
from multiprocessing import Pool
import numpy as np
import algorithms as A, tmis
from run_experiments import RUNS, BUDGET, ILP_LIMIT, FIELDS

_pb = None
def pb_():
    global _pb
    if _pb is None:
        _pb = A.Problem(tmis.load())
    return _pb

def task(args):
    kind, alg, run = args
    pb = pb_(); rng = np.random.default_rng(1000 + run)
    hist = [] if (run == 0 and kind == "stoch") else None
    t0 = time.perf_counter()
    if kind == "stoch":
        x = A.STOCHASTIC[alg](pb, rng, BUDGET, hist); ev = pb.n_evals
    elif kind == "det":
        x = A.DETERMINISTIC[alg](pb, rng); ev = 0
    else:
        x, st, bd = A.exact(pb, ILP_LIMIT); ev = 0
        hist = dict(status=int(st), bound=None if bd is None else float(bd))
    rt = time.perf_counter() - t0
    rep = pb.report(x); rep["fdl"] = float("nan")       # no real fault data
    return dict(density="tmis", size=pb.n, redundancy="", algorithm=alg, run=run,
                runtime=rt, evals=ev, **rep), hist

if __name__ == "__main__":
    tasks = [("exact", "ILP", 0)] + [("det", a, 0) for a in A.DETERMINISTIC] + \
            [("stoch", a, k) for k in range(RUNS) for a in A.STOCHASTIC]
    os.makedirs("results", exist_ok=True)
    with open("results/tmis_runs.csv", "w", newline="") as f, open("results/tmis_history.jsonl", "w") as hf, Pool(2) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore"); w.writeheader()
        for row, h in pool.imap_unordered(task, tasks):
            w.writerow(row); f.flush()
            if h is not None:
                hf.write(json.dumps(dict(key=row["algorithm"], hist=h)) + "\n")
    print("done")
