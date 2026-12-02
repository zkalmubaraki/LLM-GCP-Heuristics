import pandas as pd, numpy as np
B=pd.read_csv('baselines.csv').set_index('instance'); m=B[B.kind=='synthetic']; ds=m.DSATUR
X=pd.read_csv('ctrl_colors.csv'); X['ratio']=X.colors/X.instance.map(ds); X['split']=X.instance.map(m.split)
mean=X.groupby(['fid','split']).ratio.mean().unstack()
L=pd.read_csv('llm_colors.csv'); L['ratio']=L.colors/L.instance.map(ds); L['split']=L.instance.map(m.split)
lm=L.groupby(['fid','split']).ratio.mean().unstack()
S=pd.read_pickle('selection.pkl')
for fam in 'ULD':
    v=mean[mean.index.str.startswith(fam+'|')].test
    print(fam,'median %.3f'%v.median(), {mo: f"{100*(v>lm.loc[S.loc[mo,'r2'],'test']).mean():.0f}%" for mo in ['GPT-5.1','LLaMA','DeepSeek','GPT-4o','Claude']})
print(mean[mean.index.str.startswith('H|')].test.round(3))
for mo in S.index:
    sel=S.loc[mo,'r2']; pv=mean[mean.index.str.startswith(f'P|{mo}|')]
    bv=(pv.validation<lm.loc[sel,'validation']).sum(); bt=pv.test.min()
    # share of colorings changed
    Y=X[X.fid.str.startswith(f'P|{mo}|')]; base=L[L.fid==sel].set_index('instance').colors
    ch=(Y.colors.values!=Y.instance.map(base).values).mean()
    print(mo,'better on val %d/50'%bv,'best test %.3f'%bt,'sel test %.3f'%lm.loc[sel,'test'],'gain %.3f'%(lm.loc[sel,'test']-bt),'test better %d'%(pv.test<lm.loc[sel,'test']).sum(),'changed colorings %.1f%%'%(100*ch))

# hand-designed: all five features scaled to [0,1] (deg, sat, ucn / max degree; two-hop / its max; cc unchanged)
import engine
te = B[B.split == 'test'].index; r = []
for inst in te:
    g = engine.load(inst); D = g['deg'].max(); mx = lambda a: a / a.max() if a.max() > 0 else a
    base = mx(g['deg']) + g['cc'] + mx(g['twohop'])
    r.append(engine.ncolors(engine._greedy(g['indptr'], g['indices'], base, 1.0 / D, 1.0 / D, g['deg'])) / ds[inst])
print('H|all_scaled', round(float(np.mean(r)), 3))
