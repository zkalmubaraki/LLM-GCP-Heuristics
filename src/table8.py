"""Table 8: gap to the chromatic number on proven synthetic test graphs and on the 56 DIMACS graphs.
Needs chi.csv (from chi.py), seq_test_colors.csv and selection.pkl."""
import pandas as pd, engine, os
S = pd.read_pickle('selection.pkl'); Fo = pd.read_pickle('formulas.pkl').set_index('fid')
cols = ['GPT-5.1', 'LLaMA', 'DeepSeek', 'GPT-4o', 'Claude', 'DSATUR', 'RLF', 'FirstFit', 'WelshPowell']
d = pd.read_csv('chi.csv', index_col=0); d = d[d.proven.astype(str) == 'True']
C = pd.read_csv('seq_test_colors.csv', index_col=0)
G = C.loc[d.index, cols].sub(d.lb.astype(int), axis=0); G['scale'] = d.scale
print('proven per scale', G.groupby('scale').size().to_dict())
print(G.groupby('scale')[cols].mean().round(2).T[['small', 'medium', 'large']])
chi = pd.read_csv(os.path.join(engine.DATA, 'dimacs_chi.csv')).set_index('instance')
B = pd.read_csv('baselines.csv').set_index('instance'); rows = {}
for inst in chi.index:
    g = engine.load(inst); r = {}
    for mo in S.index:
        c = engine.color_linear(g, Fo.loc[S.loc[mo, 'r2'], 'coef']); assert engine.valid(g, c); r[mo] = engine.ncolors(c)
    rows[inst] = r
X = pd.DataFrame(rows).T
for b in ['DSATUR', 'RLF', 'FirstFit', 'WelshPowell']: X[b] = B.loc[X.index, b]
X['chi'] = chi.chi; X['family'] = chi.family; X.to_csv('dimacs_seq.csv')
Gd = X[cols].sub(X.chi, axis=0); Gd['family'] = X.family
print(Gd.groupby('family')[cols].mean().round(2).T); print('All (56):', Gd[cols].mean().round(2).to_dict())
