
import sys,time,os,csv,json; sys.path[:0]=[sys.argv[2], sys.argv[1]]
import numpy as np, pandas as pd, datagen, algorithms as A, ext, fastops as fo, tmis
from multiprocessing import Pool
from run_experiments import instance_seed, DENSITY
P={}
def pb(k):
    if k not in P:
        P.clear()
        if k[0]=="tune": P[k]=A.Problem(datagen.generate(k[1],0.2,seed=999,extra_mean=DENSITY[k[2]]))
        elif k[0]=="tmis": P[k]=A.Problem(tmis.load(sys.argv[1]+"/Test_Project_MIS.csv"))
        else: P[k]=A.Problem(datagen.generate(k[1],k[2],seed=instance_seed(*k),extra_mean=DENSITY[k[0]]))
    return P[k]

def mmas(q,rng,budget=3000,A_=20,beta=2.0,rho=0.1,ratio=50.0,hist=None):
    """ACO+RP with a MAX-MIN Ant System update (Stutzle & Hoos 2000)."""
    q.n_evals=0; tmax=1.0; tmin=tmax/ratio; tau=np.full(q.n,tmax); best,bf=None,np.inf; it=0
    while q.n_evals+A_<=budget:
        X=np.zeros((A_,q.n),bool)
        for a in range(A_):
            order=rng.permutation(q.m).astype(np.int64)
            X[a]=fo.ant_construct(tau,q.t,q.ip,q.ix,q.jp,q.jx,order,rng.random(q.m),beta)
        X=np.array([q.prune(x,rng) for x in X]); fit=q.fitness(X); i=int(np.argmin(fit)); it+=1
        if fit[i]<bf: best,bf=X[i].copy(),fit[i]
        dep=best if it%5==0 else X[i]
        tau*=(1-rho); tau[dep]+=rho*tmax; np.clip(tau,tmin,tmax,out=tau)
        if hist is not None: hist.append((q.n_evals,float(bf)))
    return q.repair(best)

T=dict(p=0.001,w=1.0,fprune=True)
def solve(alg,q,rng,h,cfg):
    pm=0.1/q.n
    if alg=="GA-T":   return ext.ga(q,rng,pm=pm,**T)
    if alg=="BPSO-T": return ext.bpso(q,rng,pm=pm,**T)
    if alg=="GA+R":   return ext.ga(q,rng,mode="repair",fprune=True)
    if alg=="BPSO+R": return ext.bpso(q,rng,mode="repair",fprune=True)
    if alg.startswith("GA_w"):   return ext.ga(q,rng,w=WT[alg.split("_w")[1]](q.n))
    if alg.startswith("BPSO_w"): return ext.bpso(q,rng,w=WT[alg.split("_w")[1]](q.n))
    if alg=="MMAS+RP": return mmas(q,rng,**cfg,hist=h)
    if alg=="GA+RP@10000":  return A.ga(q,rng,10000,use_rp=True,history=h)
    if alg=="ACO+RP@10000": return A.aco(q,rng,10000,use_rp=True,history=h)
    if alg=="MMAS+RP@10000": return mmas(q,rng,10000,**cfg,hist=h)
    if alg in A.STOCHASTIC: return A.STOCHASTIC[alg](q,rng,3000)
    return A.DETERMINISTIC[alg](q,rng)
WT={"2":lambda n:2.0,"half":lambda n:n/2,"double":lambda n:2.0*n}

def task(a):
    k,alg,run,cfg=a; q=pb(k); h=[] if "@" in alg else None
    rng=np.random.default_rng(1000+run); t=time.perf_counter()
    x=solve(alg,q,rng,h,cfg); rt=time.perf_counter()-t
    r=q.report(x)
    return dict(density=k[0],size=k[1] if len(k)>1 else q.n,redundancy=k[2] if len(k)>2 else "",algorithm=alg,run=run,
                selected=r["selected"],reduction=r["reduction"],coverage=r["coverage"],fdl=r["fdl"] if k[0]!="tmis" else "",runtime=rt), h, a

if __name__=="__main__":
    out=sys.argv[2]
    with Pool(2) as pool:
        # MMAS settings are chosen on the separate tuning instances
        cfgs=[dict(rho=r,ratio=m) for r in (0.05,0.1,0.3) for m in (10.0,50.0,200.0)]
        TT=[(("tune",n,d),"MMAS+RP",run,c) for c in cfgs for d in ("sparse","dense") for n in (1000,3000) for run in (0,1)]
        R=[]
        for row,_,a in pool.map(task,TT,chunksize=1): row.update(a[3]); R.append(row)
        R=pd.DataFrame(R); R["rel"]=R.selected/R.groupby(["density","size"]).selected.transform("min")
        g=R.groupby(["rho","ratio"]).rel.mean(); cfg=dict(zip(("rho","ratio"),map(float,g.idxmin())))
        R.to_csv(out+"/tuning_mmas.csv",index=False); print("MMAS chosen",cfg,flush=True)
        inst=[(d,n,r) for d in ("sparse","dense") for n in (1000,3000,5000) for r in (0.1,0.2,0.3)]
        algs=["GA+RP","GA-T","BPSO-T","GA+R","BPSO+R","MMAS+RP"]+[e+"_w"+w for e in ("GA","BPSO") for w in ("2","half","double")]
        J=[(k,al,run,cfg) for al in algs for k in inst for run in range(30)]
        J+=[(k,al,run,cfg) for al in ("GA+RP@10000","ACO+RP@10000","MMAS+RP@10000") for k in inst for run in range(5)]
        J+=[(("tmis",),al,run,cfg) for al in ["GA+RP","GA-T","BPSO-T","GA+R","BPSO+R","MMAS+RP","Greedy","Greedy+Prune"] for run in range(30)]
        F="density size redundancy algorithm run selected reduction coverage fdl runtime".split()
        with open(out+"/extra_runs.csv","w",newline="") as f, open(out+"/extra_history.jsonl","w") as hf:
            w=csv.DictWriter(f,fieldnames=F); w.writeheader(); t0=time.time()
            for i,(row,h,a) in enumerate(pool.imap_unordered(task,J,chunksize=3)):
                w.writerow(row); f.flush()
                if h is not None: hf.write(json.dumps(dict(key=[*a[0],a[1],a[2]],hist=h))+"\n")
                if i%500==0: print(i,len(J),round(time.time()-t0),flush=True)
        print("done",len(J))
