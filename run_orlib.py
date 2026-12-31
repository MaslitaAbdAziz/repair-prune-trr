"""All 16 methods on Beasley's OR-Library set-covering benchmarks (70 instances).
Objective: total column cost (weighted set cover). Resumable; results/orlib_runs.csv.
Usage: python run_orlib.py [workers]"""
import csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import algorithms as A, orlib

RUNS, BUDGET, ILP_LIMIT = 10, 3000, 120
FIELDS = ["instance", "group", "algorithm", "run", "cost", "selected", "runtime", "evals", "status", "bound"]
_cache = {}


def get(name):
    if name not in _cache:
        _cache.clear()
        _cache[name] = A.Problem(orlib.load(name))
    return _cache[name]


def task(args):
    kind, name, alg, run = args
    pb = get(name)
    rng = np.random.default_rng(1000 + run)
    status = bound = ""
    t0 = time.perf_counter()
    if kind == "stoch":
        x = A.STOCHASTIC[alg](pb, rng, BUDGET); ev = pb.n_evals
    elif kind == "det":
        x = A.DETERMINISTIC[alg](pb, rng); ev = 0
    else:
        x, st, bd = A.exact(pb, ILP_LIMIT); ev = 0
        status, bound = int(st), ("" if bd is None else float(bd))
        if x is None:
            x = pb.repair(np.zeros(pb.n, bool), rng)
    rt = time.perf_counter() - t0
    cov = np.asarray(pb.CT @ x.astype(np.float32)).ravel()
    assert (cov > 0).all(), (name, alg)
    return dict(instance=name, group=orlib.GROUP_OF[name], algorithm=alg, run=run,
                cost=float(pb.t[x].sum()), selected=int(x.sum()), runtime=rt, evals=ev,
                status=status, bound=bound)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    path = os.path.join("results", "orlib_runs.csv")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r["instance"], r["algorithm"], int(r["run"])) for r in csv.DictReader(f)}
    tasks = []
    for name in reversed(orlib.ALL):                   # large instances first
        cell = [("exact", name, "ILP", 0)] + [("det", name, a, 0) for a in A.DETERMINISTIC]
        cell += [("stoch", name, a, k) for k in range(RUNS) for a in A.STOCHASTIC]
        tasks += [t for t in cell if (t[1], t[2], t[3]) not in done]
    print(f"{len(tasks)} tasks, {len(done)} done", flush=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f, Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        t0 = time.time()
        for i, row in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            w.writerow(row); f.flush()
            if i % 200 == 0:
                print(f"{i}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
