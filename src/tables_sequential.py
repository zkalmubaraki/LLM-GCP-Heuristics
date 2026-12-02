import pandas as pd, numpy as np, itertools, json
from scipy import stats
from scipy.stats import studentized_range
B = pd.read_csv('baselines.csv').set_index('instance')
m = B[B.kind == 'synthetic'].copy()
ds = m.DSATUR
L = pd.read_csv('llm_colors.csv'); L['ratio'] = L.colors / L.instance.map(ds)
L['split'] = L.instance.map(m.split); L['scale'] = L.instance.map(m.scale)
F = pd.read_pickle('formulas.pkl').set_index('fid')
S = pd.read_pickle('selection.pkl')
mean = L.groupby(['fid', 'split']).ratio.mean().unstack()
models = ['LLaMA', 'GPT-5.1', 'DeepSeek', 'GPT-4o', 'Claude']
te_idx = m[m.split == 'test'].index; te = m.loc[te_idx]
P = lambda *a: print(*a)

# colors matrix on test for 9 algorithms
C = pd.DataFrame({mo: L[L.fid == S.loc[mo, 'r2']].set_index('instance').colors.reindex(te_idx) for mo in models})
for b in ['DSATUR', 'RLF', 'FirstFit', 'WelshPowell']: C[b] = te[b]
C['scale'] = te.scale
P('## Table 6 mean colors'); P(C.groupby('scale').mean().round(2).T[['small', 'medium', 'large']])
R = C[[c for c in C if c != 'scale']].div(te.DSATUR, axis=0)
rng = np.random.default_rng(2026); inst = sorted(te_idx); R = R.loc[inst]; idx = rng.integers(0, len(inst), (10000, len(inst)))
P('## ratio + CI + same/fewer')
for a in R:
    v = R[a].values; b = v[idx].mean(1)
    P(f'{a:12s} {v.mean():.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}] same {np.mean(v==1):.0%} fewer {np.mean(v<1):.0%} more {np.mean(v>1):.0%}')
P('## RLF by family (mean ratio)'); P(R.RLF.groupby(te.family).mean().round(3))
P('## Table 7')
algs = models + ['DSATUR', 'RLF', 'FirstFit', 'WelshPowell']
for sc in ['small', 'medium', 'large']:
    X = C[C.scale == sc][algs]; N = len(X); k = len(algs)
    chi, p = stats.friedmanchisquare(*[X[a] for a in algs]); rk = X.rank(axis=1).mean()
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    sig = [a for a in algs if abs(rk[a] - rk['DSATUR']) > cd and a != 'DSATUR']
    tost = {}
    for a in algs:
        if a == 'DSATUR': continue
        d = (X[a] - X.DSATUR).values; se = d.std(ddof=1) / np.sqrt(N)
        if se == 0: tost[a] = 0.0; continue
        p1 = 1 - stats.t.cdf((d.mean() + 0.5) / se, N - 1); p2 = stats.t.cdf((d.mean() - 0.5) / se, N - 1)
        tost[a] = max(p1, p2)
    P(sc, N, f'chi2={chi:.1f} p={p:.1e} CD={cd:.3f}', rk.round(4).to_dict(), 'nemenyi-sig:', sig)
    P('   TOST p:', {a: round(v, 3) for a, v in tost.items()})
# Table 9
P('## Table 9')
T1 = [f for f in F.index if f.startswith('trial1|') and F.loc[f, 'linear']]
rows = {}
for mo in ['GPT-5.1', 'Claude', 'GPT-4o', 'LLaMA', 'DeepSeek']:
    bests = []
    for r in range(1, 6):
        fs = [f for f in T1 if f.startswith(f'trial1|{mo}|{r}|')]
        bests.append(mean.loc[min(fs, key=lambda f: (mean.loc[f, 'validation'], f)), 'test'])
    fs = [f for f in T1 if f.startswith(f'trial1|{mo}|')]
    vec = lambda f: np.array([F.loc[f, 'coef'][x] for x in ['sat', 'deg', 'ucn', 'cc', 'twohop']])
    def cos(a, b):
        va, vb = vec(a), vec(b); return va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))
    per = L[(L.split == 'test')].pivot(index='instance', columns='fid', values='ratio')
    within_c, within_r, betw_c, betw_r = [], [], [], []
    for a, b in itertools.combinations(fs, 2):
        same = a.split('|')[2] == b.split('|')[2]
        c = cos(a, b); r = stats.spearmanr(per[a], per[b]).correlation
        (within_c if same else betw_c).append(c); (within_r if same else betw_r).append(r)
    satled = np.mean([np.argmax(np.abs(vec(f))) == 0 and abs(vec(f)[0]) > 0 for f in fs])
    rows[mo] = dict(mean=np.mean(bests), sd=np.std(bests, ddof=1), lo=min(bests), hi=max(bests),
                    median=np.median([mean.loc[f, 'test'] for f in fs]), cos=np.nanmean(within_c), rho=np.nanmean(within_r),
                    cos_b=np.nanmean(betw_c), rho_b=np.nanmean(betw_r), satled=satled)
pd.set_option('display.width',200); P(pd.DataFrame(rows).T.round(3).to_string())
P('median of all 125 trial formulas', round(np.median([mean.loc[f, 'test'] for f in T1]), 3))
P('## Table 10'); P(S[['a1', 'a2', 'test_t1', 'test_r1', 'test_r2']])
# generalization
P('## generalization')
par = {}
for mo in models:
    par[('refine1', mo)] = S.loc[mo, 't1']; par[('refine2b', mo)] = S.loc[mo, 'r1']
g = []
for f in F.index:
    st, mo = f.split('|')[:2]
    if st in ('refine1', 'refine2b') and F.loc[f, 'linear']:
        p = par[(st, mo)]
        g.append((mean.loc[f, 'validation'] - mean.loc[p, 'validation'], mean.loc[f, 'test'] - mean.loc[p, 'test']))
g = np.array(g); r = stats.spearmanr(g[:, 0], g[:, 1])
iv = g[:, 0] < 0
P(len(g), f'rho={r.correlation:.2f} p={r.pvalue:.0e}', 'improved val', iv.sum(), 'of which test improved', (g[iv, 1] < 0).sum(),
  'not improved', (~iv).sum(), 'of which test not improved', (g[~iv, 1] >= 0).sum())
C.to_csv('seq_test_colors.csv')
