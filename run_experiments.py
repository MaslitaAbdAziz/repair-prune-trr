"""Run the full experiment grid in parallel; results are appended to CSV so the
run can be resumed.

Grid: size {1000,3000,5000} x redundancy {10,20,30%} x density {sparse,dense}
      = 18 instances (one fixed instance per cell).
Algorithms: 12 stochastic variants x RUNS independent runs (equal budget of
      BUDGET fitness evaluations), 3 deterministic heuristics (timed 5x),
      exact MILP (HiGHS) with a time limit as optimum / reference.

Usage: python run_experiments.py [workers]
"""
import csv, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np

import datagen
import algorithms as A

SIZES = (1000, 3000, 5000)
REDUNDANCY = (0.1, 0.2, 0.3)
DENSITY = {"sparse": 6.0, "dense": 15.0}
RUNS = 30
BUDGET = 3000
ILP_LIMIT = 120
OUT = "results"
FIELDS = ["density", "size", "redundancy", "algorithm", "run", "selected",
          "reduction", "time_reduction", "coverage", "fdl", "fitness",
          "runtime", "evals"]

_cache = {}


def instance_seed(d, n, r):
    return zlib.crc32(f"{d}-{n}-{r}".encode()) % 100000


def get_problem(d, n, r):
    key = (d, n, r)
    if key not in _cache:
        inst = datagen.generate(n, r, seed=instance_seed(d, n, r),
                                extra_mean=DENSITY[d])
        _cache.clear()                   # keep memory small
        _cache[key] = A.Problem(inst)
    return _cache[key]


def task(args):
    kind, d, n, r, alg, run = args
    pb = get_problem(d, n, r)
    rng = np.random.default_rng(1000 + run)
    hist = [] if (run == 0 and kind == "stoch") else None
    if kind == "stoch":
        t0 = time.perf_counter()
        x = A.STOCHASTIC[alg](pb, rng, BUDGET, hist)
        rt, ev = time.perf_counter() - t0, pb.n_evals
    elif kind == "det":
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            x = A.DETERMINISTIC[alg](pb, np.random.default_rng(1000 + run))
            ts.append(time.perf_counter() - t0)
        rt, ev = float(np.median(ts)), 0
    else:                                # exact
        t0 = time.perf_counter()
        x, status, bound = A.exact(pb, ILP_LIMIT)
        rt, ev = time.perf_counter() - t0, 0
        hist = dict(status=int(status), bound=None if bound is None else float(bound))
        if x is None:                    # no incumbent within the limit
            x = pb.repair(np.zeros(pb.n, bool), rng)
            hist["no_incumbent"] = True
    rep = pb.report(x)
    row = dict(density=d, size=n, redundancy=r, algorithm=alg, run=run,
               runtime=rt, evals=ev, **rep)
    return row, hist


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "runs.csv")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                done.add((row["density"], int(row["size"]), float(row["redundancy"]),
                          row["algorithm"], int(row["run"])))
    tasks = []
    for d in DENSITY:
        for n in SIZES:
            for r in REDUNDANCY:
                cell = [("exact", d, n, r, "ILP", 0)]
                cell += [("det", d, n, r, a, 0) for a in A.DETERMINISTIC]
                cell += [("stoch", d, n, r, a, k) for k in range(RUNS)
                         for a in A.STOCHASTIC]
                tasks += [t for t in cell if (t[1], t[2], t[3], t[4], t[5]) not in done]
    print(f"{len(tasks)} tasks to run, {len(done)} already done", flush=True)
    new = not os.path.exists(path)
    hist_path = os.path.join(OUT, "history.jsonl")
    with open(path, "a", newline="") as f, open(hist_path, "a") as hf, \
            Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        t0 = time.time()
        for i, (row, hist) in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            w.writerow(row)
            f.flush()
            if hist is not None:
                hf.write(json.dumps(dict(key=[row["density"], row["size"], row["redundancy"],
                                              row["algorithm"]], hist=hist)) + "\n")
                hf.flush()
            if i % 100 == 0:
                print(f"{i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
