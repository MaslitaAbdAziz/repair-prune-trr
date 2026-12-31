
import sys,time,itertools,json; sys.path[:0]=[sys.argv[2], sys.argv[1]]
import numpy as np, pandas as pd, datagen, algorithms as A, ext
from multiprocessing import Pool
from run_experiments import DENSITY
INST=[(d,n) for d in ("sparse","dense") for n in (1000,3000)]
P={}
def pb(k):
    if k not in P: P[k]=A.Problem(datagen.generate(k[1],0.2,seed=999,extra_mean=DENSITY[k[0]]))
    return P[k]
def task(a):
    eng,p,pm,w,k,run=a; q=pb(k)
    f=ext.ga if eng=="GA" else ext.bpso
    x=f(q,np.random.default_rng(5000+run),3000,p=p,pm=None if pm is None else pm/q.n,w=q.n if w=="n" else w,fprune=True)
    return dict(engine=eng,p=p,pm=str(pm),w=str(w),density=k[0],size=k[1],run=run,selected=int(x.sum()))
if __name__=="__main__":
    ps=[0.02,0.05,0.1,0.2,0.3,0.5]; ws=[1,2,5,"n"]
    T=[("GA",p,pm,w,k,r) for p in ps for pm in (0.5,1,5,30) for w in ws for k in INST for r in range(2)]
    T+=[("BPSO",p,pm,w,k,r) for p in ps for pm in (0.5,2,10) for w in ws for k in INST for r in range(2)]
    with Pool(2) as pool: R=pool.map(task,T,chunksize=4)
    pd.DataFrame(R).to_csv(sys.argv[2]+"/tuning.csv",index=False); print(len(R),"runs")
