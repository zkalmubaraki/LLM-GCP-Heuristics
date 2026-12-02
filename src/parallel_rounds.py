import engine, numpy as np, pandas as pd
from numba import njit
from multiprocessing import Pool
@njit(cache=True)
def sim(indptr, indices, base, a_sat, a_ucn, deg, rnd):
    n=len(base); color=-np.ones(n,np.int64); sat=np.zeros(n); ucn=deg.copy()
    maxd=0
    for v in range(n):
        if indptr[v+1]-indptr[v]>maxd: maxd=indptr[v+1]-indptr[v]
    seen=np.zeros((n,maxd+2),np.uint8); mark=np.zeros(maxd+3,np.int64); st=0; R=0; left=n
    sc=np.empty(n)
    while left>0:
        R+=1
        for v in range(n):
            if color[v]<0: sc[v]=rnd[v] if a_sat!=a_sat else np.round(base[v]+a_sat*sat[v]+a_ucn*ucn[v],9)
        win=np.zeros(n,np.bool_)
        for v in range(n):
            if color[v]>=0: continue
            ok=True
            for j in range(indptr[v],indptr[v+1]):
                u=indices[j]
                if color[u]<0 and (sc[u]>sc[v] or (sc[u]==sc[v] and u>v)): ok=False; break
            win[v]=ok
        newc=-np.ones(n,np.int64)
        for v in range(n):
            if win[v]:
                st+=1
                for j in range(indptr[v],indptr[v+1]):
                    c=color[indices[j]]
                    if c>=0: mark[c]=st
                c=0
                while mark[c]==st: c+=1
                newc[v]=c
        for v in range(n):
            if win[v]:
                color[v]=newc[v]; left-=1
        for v in range(n):
            if win[v]:
                c=color[v]
                for j in range(indptr[v],indptr[v+1]):
                    u=indices[j]
                    if color[u]<0:
                        ucn[u]-=1
                        if seen[u,c]==0: seen[u,c]=1; sat[u]+=1
    return R
S=pd.read_pickle('selection.pkl'); Fo=pd.read_pickle('formulas.pkl').set_index('fid')
def run(inst):
    g=engine.load(inst); out={}
    for mo in S.index:
        c=Fo.loc[S.loc[mo,'r2'],'coef']
        base=c['deg']*g['deg']+c['cc']*g['cc']+c['twohop']*g['twohop']
        out[mo]=sim(g['indptr'],g['indices'],base,c['sat'],c['ucn'],g['deg'],np.zeros(1))
    rng=np.random.default_rng(2026); rnd=rng.random(g['n'])
    out['random']=sim(g['indptr'],g['indices'],np.zeros(g['n']),np.nan,0.0,g['deg'],rnd)
    return inst,out
if __name__=='__main__':
    m=engine.manifest(); te=m[m.split=='test']
    with Pool(2) as p: r=dict(p.map(run,te.instance))
    d=pd.DataFrame(r).T; d['scale']=te.set_index('instance').scale; d.to_csv('rounds.csv')
    print(d.groupby('scale').mean().round(1)); print(d.drop(columns='scale').max())
