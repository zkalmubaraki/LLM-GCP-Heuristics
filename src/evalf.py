"""Evaluate a list of linear formulas on all synthetic graphs (or a subset).
Usage: python3 evalf.py formulas.pkl out.csv [split]
"""
import sys, pickle, engine, pandas as pd, numpy as np, time
from multiprocessing import Pool

def work(args):
    inst, F = args
    g = engine.load(inst); rows = []
    for fid, coef in F:
        c = engine.color_linear(g, coef)
        assert engine.valid(g, c)
        rows.append((fid, inst, engine.ncolors(c)))
    return rows

if __name__ == '__main__':
    F = pickle.load(open(sys.argv[1], 'rb'))  # list of (fid, coef)
    m = engine.manifest(); m = m[m.kind == 'synthetic']
    if len(sys.argv) > 3: m = m[m.split == sys.argv[3]]
    t = time.time(); out = []
    with Pool(2) as p:
        for r in p.imap_unordered(work, [(i, F) for i in m.instance]): out += r
    pd.DataFrame(out, columns=['fid', 'instance', 'colors']).to_csv(sys.argv[2], index=False)
    print('done', len(out), round(time.time() - t))
