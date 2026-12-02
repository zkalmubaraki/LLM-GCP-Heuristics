import engine, pandas as pd, numpy as np, pickle
from scipy import stats
from multiprocessing import Pool
F=pickle.load(open('F_llm.pkl','rb'))
def run(inst):
    g=engine.load(inst); return inst,{fid:engine.dominance(g,coef) for fid,coef in F}
if __name__=='__main__':
    m=engine.manifest(); med=m[(m.scale=='medium')&(m.split=='test')]
    with Pool(2) as p: r=dict(p.map(run,med.instance))
    D=pd.DataFrame(r); D.to_csv('dominance_medium.csv')
    B=pd.read_csv('baselines.csv').set_index('instance'); ds=B.DSATUR
    L=pd.read_csv('llm_colors.csv'); L['r']=L.colors/L.instance.map(ds); te=set(B[B.split=='test'].index)
    q=L[L.instance.isin(te)].groupby('fid').r.mean()
    S=pd.read_pickle('selection.pkl')
    sets={}
    srt=sorted(med.instance); 
    for k in [6]:
        sets[f'first{k}perfam']=[i for f in ['BA','ER','WS'] for i in sorted([x for x in srt if x.startswith(f)])[:k]]
    for nm,s in sets.items():
        dm=D[s].mean(axis=1); r=stats.spearmanr(dm, q.reindex(dm.index))
        print('saturation dominance on the first six medium test graphs of each family:',len(s),'rho %.2f p %.0e'%(r.correlation,r.pvalue), {mo:round(dm[S.loc[mo,'r2']],3) for mo in S.index})
