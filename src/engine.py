"""Graphs, features and the score-based greedy engine (Algorithm 1)."""
import os, numpy as np, pandas as pd, networkx as nx, scipy.sparse as sps, pickle
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CACHE = os.path.join(ROOT, 'cache')
os.makedirs(CACHE, exist_ok=True)

def manifest():
    return pd.read_csv(f'{DATA}/graphs_manifest.csv')

def load(inst):
    p = f'{CACHE}/{inst}.pkl'
    if os.path.exists(p):
        return pickle.load(open(p, 'rb'))
    with open(f'{DATA}/graphs/{inst}.txt') as f:
        n, m = map(int, f.readline().split())
        E = np.loadtxt(f, dtype=np.int64, ndmin=2)
    E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, axis=1), axis=0)
    A = sps.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1; A.sort_indices()
    deg = np.diff(A.indptr).astype(np.float64)
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(E.tolist())
    cl = nx.clustering(G); cc = np.array([cl[i] for i in range(n)], dtype=np.float64)
    A2 = (A @ A).tocsr(); A2.setdiag(0); A2.eliminate_zeros()
    A2b = A2.copy(); A2b.data[:] = 1
    two = np.asarray((A2b - A2b.multiply(A)).sum(axis=1)).ravel().astype(np.float64)
    g = dict(n=n, m=len(E), indptr=A.indptr.astype(np.int64), indices=A.indices.astype(np.int64),
             deg=deg, cc=cc, twohop=two, E=E)
    pickle.dump(g, open(p, 'wb'))
    return g

@njit(cache=True)
def _greedy(indptr, indices, base, a_sat, a_ucn, deg):
    n = len(base)
    maxd = 0
    for v in range(n):
        d = indptr[v + 1] - indptr[v]
        if d > maxd: maxd = d
    C = maxd + 2
    seen = np.zeros((n, C), dtype=np.uint8)
    sat = np.zeros(n, dtype=np.int64)
    ucn = deg.copy()
    color = -np.ones(n, dtype=np.int64)
    cur = np.empty(n)
    cap = n + 2 * len(indices) + 8
    hk = np.empty(cap); hv = np.empty(cap, dtype=np.int64); size = 0
    for v in range(n):
        s = np.round(base[v] + a_sat * sat[v] + a_ucn * ucn[v], 9)
        cur[v] = s
        # push (-s, v)
        i = size; hk[i] = -s; hv[i] = v; size += 1
        while i > 0:
            p = (i - 1) // 2
            if hk[p] > hk[i] or (hk[p] == hk[i] and hv[p] > hv[i]):
                hk[p], hk[i] = hk[i], hk[p]; hv[p], hv[i] = hv[i], hv[p]; i = p
            else: break
    mark = np.zeros(C + 1, dtype=np.int64); stamp = 0
    done = 0
    while done < n:
        k = hk[0]; v = hv[0]
        size -= 1; hk[0] = hk[size]; hv[0] = hv[size]; i = 0
        while True:
            l = 2 * i + 1; r = l + 1; b = i
            if l < size and (hk[l] < hk[b] or (hk[l] == hk[b] and hv[l] < hv[b])): b = l
            if r < size and (hk[r] < hk[b] or (hk[r] == hk[b] and hv[r] < hv[b])): b = r
            if b == i: break
            hk[b], hk[i] = hk[i], hk[b]; hv[b], hv[i] = hv[i], hv[b]; i = b
        if color[v] >= 0 or -k != cur[v]:
            continue
        stamp += 1
        for j in range(indptr[v], indptr[v + 1]):
            c = color[indices[j]]
            if c >= 0: mark[c] = stamp
        c = 0
        while mark[c] == stamp: c += 1
        color[v] = c; done += 1
        for j in range(indptr[v], indptr[v + 1]):
            u = indices[j]
            if color[u] >= 0: continue
            ucn[u] -= 1
            if seen[u, c] == 0:
                seen[u, c] = 1; sat[u] += 1
            s = np.round(base[u] + a_sat * sat[u] + a_ucn * ucn[u], 9)
            cur[u] = s
            i = size; hk[i] = -s; hv[i] = u; size += 1
            while i > 0:
                p = (i - 1) // 2
                if hk[p] > hk[i] or (hk[p] == hk[i] and hv[p] > hv[i]):
                    hk[p], hk[i] = hk[i], hk[p]; hv[p], hv[i] = hv[i], hv[p]; i = p
                else: break
    return color

def color_linear(g, coef):
    """coef: dict over sat,deg,ucn,cc,twohop."""
    base = coef.get('deg', 0) * g['deg'] + coef.get('cc', 0) * g['cc'] + coef.get('twohop', 0) * g['twohop']
    return _greedy(g['indptr'], g['indices'], base.astype(np.float64), float(coef.get('sat', 0)), float(coef.get('ucn', 0)), g['deg'])

def dsatur(g):
    big = float(g['deg'].max() + 1)
    return _greedy(g['indptr'], g['indices'], g['deg'].copy(), big, 0.0, g['deg'])

@njit(cache=True)
def _order_color(indptr, indices, order):
    n = len(order); color = -np.ones(n, dtype=np.int64); mark = np.zeros(n + 2, dtype=np.int64); st = 0
    for v in order:
        st += 1
        for j in range(indptr[v], indptr[v + 1]):
            c = color[indices[j]]
            if c >= 0: mark[c] = st
        c = 0
        while mark[c] == st: c += 1
        color[v] = c
    return color

def first_fit(g):
    return _order_color(g['indptr'], g['indices'], np.arange(g['n']))

def welsh_powell(g):
    order = np.lexsort((np.arange(g['n']), -g['deg']))
    return _order_color(g['indptr'], g['indices'], order)

def rlf(g, tie='index'):
    n = g['n']; ip, ix = g['indptr'], g['indices']
    nb = [set(ix[ip[v]:ip[v + 1]].tolist()) for v in range(n)]
    color = [-1] * n; U = set(range(n)); c = 0
    while U:
        # degree within uncolored subgraph
        dU = {v: len(nb[v] & U) for v in U}
        v0 = min(U, key=lambda v: (-dU[v], v))
        cls = {v0}; W = set(nb[v0] & U); P = U - {v0} - W
        while P:
            best = min(P, key=lambda v: (-len(nb[v] & W), (len(nb[v] & P) if tie == 'minP' else 0), v))
            cls.add(best); newW = nb[best] & P; W |= newW; P -= newW | {best}
        for v in cls: color[v] = c
        U -= cls; c += 1
    return np.array(color)

def ncolors(col):
    return int(col.max()) + 1

def valid(g, col):
    E = g['E']
    return bool((col >= 0).all() and (col[E[:, 0]] != col[E[:, 1]]).all())

@njit(cache=True)
def _greedy_dom(indptr, indices, base, a_sat, a_ucn, deg):
    """Same as _greedy, but returns the share of steps whose chosen vertex has maximal saturation."""
    n = len(base); maxd = 0
    for v in range(n):
        d = indptr[v + 1] - indptr[v]
        if d > maxd: maxd = d
    C = maxd + 2
    seen = np.zeros((n, C), dtype=np.uint8); sat = np.zeros(n, dtype=np.int64); ucn = deg.copy()
    color = -np.ones(n, dtype=np.int64); cur = np.empty(n)
    cnt = np.zeros(C + 1, dtype=np.int64); cnt[0] = n; smax = 0; hits = 0
    cap = n + 2 * len(indices) + 8
    hk = np.empty(cap); hv = np.empty(cap, dtype=np.int64); size = 0
    for v in range(n):
        s = np.round(base[v] + a_sat * sat[v] + a_ucn * ucn[v], 9); cur[v] = s
        i = size; hk[i] = -s; hv[i] = v; size += 1
        while i > 0:
            p = (i - 1) // 2
            if hk[p] > hk[i] or (hk[p] == hk[i] and hv[p] > hv[i]):
                hk[p], hk[i] = hk[i], hk[p]; hv[p], hv[i] = hv[i], hv[p]; i = p
            else: break
    mark = np.zeros(C + 1, dtype=np.int64); stamp = 0; done = 0
    while done < n:
        k = hk[0]; v = hv[0]
        size -= 1; hk[0] = hk[size]; hv[0] = hv[size]; i = 0
        while True:
            l = 2 * i + 1; r = l + 1; b = i
            if l < size and (hk[l] < hk[b] or (hk[l] == hk[b] and hv[l] < hv[b])): b = l
            if r < size and (hk[r] < hk[b] or (hk[r] == hk[b] and hv[r] < hv[b])): b = r
            if b == i: break
            hk[b], hk[i] = hk[i], hk[b]; hv[b], hv[i] = hv[i], hv[b]; i = b
        if color[v] >= 0 or -k != cur[v]: continue
        while smax > 0 and cnt[smax] == 0: smax -= 1
        if sat[v] == smax: hits += 1
        cnt[sat[v]] -= 1
        stamp += 1
        for j in range(indptr[v], indptr[v + 1]):
            c = color[indices[j]]
            if c >= 0: mark[c] = stamp
        c = 0
        while mark[c] == stamp: c += 1
        color[v] = c; done += 1
        for j in range(indptr[v], indptr[v + 1]):
            u = indices[j]
            if color[u] >= 0: continue
            ucn[u] -= 1
            if seen[u, c] == 0:
                seen[u, c] = 1; cnt[sat[u]] -= 1; sat[u] += 1; cnt[sat[u]] += 1
                if sat[u] > smax: smax = sat[u]
            s = np.round(base[u] + a_sat * sat[u] + a_ucn * ucn[u], 9); cur[u] = s
            i = size; hk[i] = -s; hv[i] = u; size += 1
            while i > 0:
                p = (i - 1) // 2
                if hk[p] > hk[i] or (hk[p] == hk[i] and hv[p] > hv[i]):
                    hk[p], hk[i] = hk[i], hk[p]; hv[p], hv[i] = hv[i], hv[p]; i = p
                else: break
    return hits / n

def dominance(g, coef):
    base = coef.get('deg', 0) * g['deg'] + coef.get('cc', 0) * g['cc'] + coef.get('twohop', 0) * g['twohop']
    return _greedy_dom(g['indptr'], g['indices'], base.astype(np.float64), float(coef.get('sat', 0)), float(coef.get('ucn', 0)), g['deg'])
