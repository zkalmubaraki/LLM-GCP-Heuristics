import engine, numpy as np, pandas as pd, networkx as nx, json, time
from ortools.sat.python import cp_model
from multiprocessing import Pool
def omega(g):
    G=nx.Graph(); G.add_nodes_from(range(g['n'])); G.add_edges_from(g['E'].tolist())
    return max(nx.find_cliques(G),key=len)
def cpsat(g,cl,ub,tl):
    n=g['n']; K=ub; m=cp_model.CpModel()
    x={(v,c):m.NewBoolVar('') for v in range(n) for c in range(K)}; y=[m.NewBoolVar('') for c in range(K)]
    for v in range(n):
        m.AddExactlyOne(x[v,c] for c in range(K))
        for c in range(K): m.AddImplication(x[v,c],y[c])
    for u,v in g['E']:
        for c in range(K): m.AddBoolOr([x[u,c].Not(),x[v,c].Not()])
    for i,v in enumerate(cl): m.Add(x[v,i]==1)
    for c in range(K-1): m.AddImplication(y[c+1],y[c])
    m.Minimize(sum(y)); s=cp_model.CpSolver(); s.parameters.max_time_in_seconds=tl; s.parameters.num_workers=2
    r=s.Solve(m); return int(s.ObjectiveValue()), int(s.BestObjectiveBound()), r==cp_model.OPTIMAL
def run(a):
    inst,best,scale=a; g=engine.load(inst); cl=omega(g); w=len(cl)
    if best==w: return inst,(w,best,True,'clique')
    tl=120 if scale=='small' else 180
    if scale!='small' and inst.startswith('ER'): return inst,(w,best,False,'skip-ER')
    ub,lb,opt=cpsat(g,cl,best,tl); return inst,(max(lb,w),ub,opt,'cpsat')
if __name__=='__main__':
    m=engine.manifest(); m=m[(m.kind=='synthetic')&(m.split=='test')]
    B=pd.read_csv('baselines.csv').set_index('instance')
    L=pd.read_csv('llm_colors.csv'); X=pd.read_csv('ctrl_colors.csv')
    best=pd.concat([L,X]).groupby('instance').colors.min()
    best=pd.concat([best,B[['DSATUR','RLF','FirstFit','WelshPowell']].min(axis=1)],axis=1).min(axis=1)
    t=time.time()
    with Pool(2) as p: r=dict(p.imap_unordered(run,[(i,int(best[i]),s) for i,s in zip(m.instance,m.scale)]))
    d=pd.DataFrame(r,index=['lb','ub','proven','how']).T; d['scale']=m.set_index('instance').scale; d.to_csv('chi.csv')
    print(round(time.time()-t)); print(d.groupby(['scale','how']).proven.agg(['sum','count']))
    er=d[(d.scale!='small')&d.index.str.startswith('ER')]; print('ER open: lb mean %.2f best mean %.2f'%(er.lb.astype(float).mean(),er.ub.astype(float).mean()))
