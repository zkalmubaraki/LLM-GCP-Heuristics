"""GPU results (Tables 5, 12, 13, 14, Figure 7 data and Section 4.5 text) from the Colab run files.

gpu_runs/val_trial1   Trial-1 programs on the 60 validation graphs
gpu_runs/trial1_test  Trial-1 programs and baselines on the test and DIMACS graphs
gpu_runs/round1       refinement round 1 programs (C1_*) and baselines, 210 synthetic graphs
gpu_runs/round2       refinement round 2 programs (C2_*), final programs and baselines incl. DIMACS (one session)
"""
import os, itertools, collections
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import studentized_range
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda s: pd.read_csv(os.path.join(ROOT, 'gpu_runs', s, 'results.csv'))
CL = lambda s: pd.read_csv(os.path.join(ROOT, 'gpu_runs', s, 'compile_log.csv'))
v, t1, r1, r2 = R('val_trial1'), R('trial1_test'), R('round1'), R('round2')
val = set(v.instance); syn = set(r1.instance); test = sorted(syn - val); dim = sorted(set(r2.instance) - syn)
models = ['Claude', 'GPT-5.1', 'GPT-4o', 'DeepSeek', 'LLaMA']

# ---- Table 12: outcome of every program per stage
stages = {'Trial 1': (pd.concat([v, t1[t1.instance.isin(syn)]]), '', CL('val_trial1')),
          'Round 1': (r1[r1.instance.isin(syn)], 'C1_', CL('round1')),
          'Round 2': (r2[r2.instance.isin(syn)], 'C2_', CL('round2'))}
T12 = {}
for st, (d, pref, cl) in stages.items():
    cnt = collections.Counter()
    for m in models:
        for k in range(1, 6):
            p = f'{pref}{m}_R{k}'; c = cl[cl.program == p]
            if len(c) == 0: cat = 'No program in the answer'
            elif not bool(c.compiled.iloc[0]): cat = 'Did not compile'
            else:
                x = d[d.program == p]; nok = int((x.status == 'ok').sum())
                if nok == 210: cat = 'Fully correct'
                elif nok > 0: cat = 'Valid on some graphs'
                else:
                    f = x.status.replace({'negative_color': 'uncolored vertices', 'invalid_coloring': 'conflicting colors'})
                    f = f.where(~f.str.startswith('exit'), 'crash').replace({'timeout': 'time-out'})
                    cat = 'No valid coloring: ' + f.value_counts().idxmax()
            cnt[cat] += 1
    T12[st] = cnt
print('## Table 12'); print(pd.DataFrame(T12).fillna(0).astype(int))

# ---- Table 13 / 14 / Figure 7: final programs on the test graphs
P = {'Claude': ('C2_Claude_R3', r2), 'GPT-5.1': ('C2_GPT-5.1_R5', r2), 'Jones-Plassmann': ('jones_plassmann', r1),
     'Luby MIS': ('luby_mis', r1), 'cuSPARSE': ('cusparse_csrcolor', r1)}
M = {}
for k, (p, d) in P.items():
    x = d[(d.program == p) & d.instance.isin(test)].set_index('instance')
    assert len(x) == 150 and (x.status == 'ok').all(); M[k] = x.colors.reindex(test)
M = pd.DataFrame(M); M['scale'] = [i.split('_')[1] for i in M.index]; M['family'] = [i.split('_')[0] for i in M.index]
names = list(P)
print('## Table 13 (mean colors on test graphs)'); print(M.groupby('scale')[names].mean().round(2).T[['small', 'medium', 'large']])
print('## Table 14')
for sc in ['small', 'medium', 'large']:
    X = M[M.scale == sc][names]; N, k = len(X), 5
    chi, p = stats.friedmanchisquare(*[X[c] for c in names]); rk = X.rank(axis=1).mean()
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    print(sc, N, f'chi2={chi:.1f} p={p:.1e} CD={cd:.2f}', rk.round(2).to_dict())
for sc in ['small', 'medium', 'large']:
    X = M[M.scale == sc]
    print(sc, {a: f"vs JP {100*(1-X[a].mean()/X['Jones-Plassmann'].mean()):.1f}%, vs Luby {100*(1-X[a].mean()/X['Luby MIS'].mean()):.1f}%" for a in ['Claude', 'GPT-5.1']})
for f in ['BA', 'ER', 'WS']:
    X = M[M.family == f]; print(f, {a: f"vs JP {100*(1-X[a].mean()/X['Jones-Plassmann'].mean()):.1f}%" for a in ['Claude', 'GPT-5.1']})
for a in ['Claude', 'GPT-5.1']:
    print(a, 'vs JP: fewer %.0f%% more %.0f%%' % (100 * (M[a] < M['Jones-Plassmann']).mean(), 100 * (M[a] > M['Jones-Plassmann']).mean()))

# DIMACS (same session: round 2)
chi = pd.read_csv(os.path.join(ROOT, 'data', 'dimacs_chi.csv')).set_index('instance').chi
print('## DIMACS (gap, optimal share, median kernel ms; same session)')
T = {}
for k, (p, _) in P.items():
    y = r2[(r2.program == p) & r2.instance.isin(dim)].set_index('instance'); gap = y.colors - chi.reindex(y.index)
    T[k] = y.time_ms
    print(k, len(y), 'gap %.2f optimal %.0f%% median %.2f ms' % (gap.mean(), 100 * (gap == 0).mean(), y.time_ms.median()))
T = pd.DataFrame(T)
for a in ['Claude', 'GPT-5.1']:
    print(a, {b: f'faster on {(T[a] < T[b]).sum()}/56' for b in ['Jones-Plassmann', 'Luby MIS', 'cuSPARSE']})
for p in ['C2_GPT-4o_R4']:
    print(p, 'valid on test', int((r2[(r2.program == p) & r2.instance.isin(test)].status == 'ok').sum()), 'DIMACS', int((r2[(r2.program == p) & r2.instance.isin(dim)].status == 'ok').sum()))
print('DeepSeek_R1 valid on test', int((t1[(t1.program == 'DeepSeek_R1') & t1.instance.isin(test)].status == 'ok').sum()),
      'DIMACS', int((t1[(t1.program == 'DeepSeek_R1') & t1.instance.isin(dim)].status == 'ok').sum()))

# agreement between the fully correct Trial-1 programs (test graphs)
d = t1[t1.instance.isin(test)]; progs = ['Claude_R1', 'Claude_R4', 'GPT-5.1_R4']
A = pd.DataFrame({p: d[d.program == p].set_index('instance').colors for p in progs + ['jones_plassmann', 'luby_mis']})
llm = [100 * (A[a] == A[b]).mean() for a, b in itertools.combinations(progs, 2)]
base = [100 * (A[a] == A[b]).mean() for a in progs for b in ['jones_plassmann', 'luby_mis']]
print('agreement: LLM pairs %.0f-%.0f%%, vs baselines %.0f-%.0f%%' % (min(llm), max(llm), min(base), max(base)))
