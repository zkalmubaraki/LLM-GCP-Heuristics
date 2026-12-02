import pandas as pd, numpy as np, pickle
from scipy import stats
B = pd.read_csv('baselines.csv').set_index('instance')
m = B[B.kind == 'synthetic']
ds = m.DSATUR
L = pd.read_csv('llm_colors.csv'); L['ratio'] = L.colors / L.instance.map(ds)
L['split'] = L.instance.map(m.split); L['scale'] = L.instance.map(m.scale)
F = pd.read_pickle('formulas.pkl').set_index('fid')
mean = L.groupby(['fid', 'split']).ratio.mean().unstack()
models = ['Claude', 'DeepSeek', 'GPT-4o', 'GPT-5.1', 'LLaMA']
out = {}

def best(fids):
    fids = [f for f in fids if f in mean.index]
    return min(fids, key=lambda f: (mean.loc[f, 'validation'], f))

sel = {}
for mo in models:
    t1 = [f for f in F.index if f.startswith(f'trial1|{mo}|') and F.loc[f, 'linear']]
    p0 = best(t1)
    r1 = [f for f in F.index if f.startswith(f'refine1|{mo}|') and F.loc[f, 'linear']]
    c1 = best(r1)
    p1 = c1 if mean.loc[c1, 'validation'] < mean.loc[p0, 'validation'] else p0
    r2 = [f for f in F.index if f.startswith(f'refine2b|{mo}|') and F.loc[f, 'linear']]
    c2 = best(r2)
    p2 = c2 if mean.loc[c2, 'validation'] < mean.loc[p1, 'validation'] else p1
    imp1 = sum(mean.loc[f, 'validation'] < mean.loc[p0, 'validation'] for f in r1)
    imp2 = sum(mean.loc[f, 'validation'] < mean.loc[p1, 'validation'] for f in r2)
    # improved answers (of 5): an answer improved if any of its variants beat the parent
    a1 = len({f.split('|')[2] for f in r1 if mean.loc[f, 'validation'] < mean.loc[p0, 'validation']})
    a2 = len({f.split('|')[2] for f in r2 if mean.loc[f, 'validation'] < mean.loc[p1, 'validation']})
    sel[mo] = dict(t1=p0, r1=p1, r2=p2, a1=a1, a2=a2,
                   test_t1=mean.loc[p0, 'test'], test_r1=mean.loc[p1, 'test'], test_r2=mean.loc[p2, 'test'])
S = pd.DataFrame(sel).T
print(S)
for mo in models: print(mo, S.loc[mo, 'r2'], F.loc[S.loc[mo, 'r2'], 'expr'])
S.to_pickle('selection.pkl')
