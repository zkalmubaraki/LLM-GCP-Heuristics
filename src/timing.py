"""Pure-Python reference implementation (Algorithm 1) used for the runtime measurements.
Single process, time.perf_counter, test graphs."""
import heapq, time, numpy as np, pandas as pd, scipy.sparse as sps, engine, sys

def features(g, need_cc, need_two):
    n = g['n']; A = sps.csr_matrix((np.ones(len(g['indices'])), g['indices'], g['indptr']), shape=(n, n))
    deg = np.diff(A.indptr).astype(float); cc = two = None
    if need_cc or need_two:
        A2 = A @ A
        if need_cc:
            tri = np.asarray(A2.multiply(A).sum(axis=1)).ravel() / 2
            pairs = deg * (deg - 1) / 2
            cc = np.divide(tri, pairs, out=np.zeros(n), where=pairs > 0)
        if need_two:
            B = A2.tocsr(); B.setdiag(0); B.eliminate_zeros(); B.data[:] = 1
            two = np.asarray((B - B.multiply(A)).sum(axis=1)).ravel()
    return deg, cc, two

def greedy(g, coef, deg, cc, two):
    n = g['n']; ip, ix = g['indptr'].tolist(), g['indices'].tolist()
    a_s, a_d, a_u, a_c, a_t = (coef.get(k, 0.0) for k in ['sat', 'deg', 'ucn', 'cc', 'twohop'])
    base = [a_d * deg[v] + (a_c * cc[v] if cc is not None else 0.0) + (a_t * two[v] if two is not None else 0.0) for v in range(n)]
    sat = [0] * n; ucn = [int(d) for d in deg]; color = [-1] * n; nbc = [set() for _ in range(n)]
    cur = [round(base[v] + a_u * ucn[v], 9) for v in range(n)]
    h = [(-cur[v], v) for v in range(n)]; heapq.heapify(h); done = 0
    while done < n:
        k, v = heapq.heappop(h)
        if color[v] >= 0 or -k != cur[v]: continue
        used = {color[u] for u in ix[ip[v]:ip[v + 1]] if color[u] >= 0}
        c = 0
        while c in used: c += 1
        color[v] = c; done += 1
        for u in ix[ip[v]:ip[v + 1]]:
            if color[u] >= 0: continue
            ucn[u] -= 1
            if c not in nbc[u]: nbc[u].add(c); sat[u] += 1
            s_new = round(base[u] + a_s * sat[u] + a_u * ucn[u], 9)
            if s_new != cur[u]:
                cur[u] = s_new; heapq.heappush(h, (-s_new, u))
    return color

def greedy_rescan(g, coef, deg, cc, two):
    n = g['n']; ip, ix = g['indptr'].tolist(), g['indices'].tolist()
    a_s, a_d, a_u, a_c, a_t = (coef.get(k, 0.0) for k in ['sat', 'deg', 'ucn', 'cc', 'twohop'])
    base = [a_d * deg[v] + (a_c * cc[v] if cc is not None else 0.0) + (a_t * two[v] if two is not None else 0.0) for v in range(n)]
    sat = [0] * n; ucn = [int(d) for d in deg]; color = [-1] * n; nbc = [set() for _ in range(n)]; U = set(range(n))
    while U:
        v = max(U, key=lambda x: (round(base[x] + a_s * sat[x] + a_u * ucn[x], 9), -x))
        used = {color[u] for u in ix[ip[v]:ip[v + 1]] if color[u] >= 0}
        c = 0
        while c in used: c += 1
        color[v] = c; U.discard(v)
        for u in ix[ip[v]:ip[v + 1]]:
            if color[u] < 0:
                ucn[u] -= 1
                if c not in nbc[u]: nbc[u].add(c); sat[u] += 1
    return color

def dsatur(g, deg):
    n = g['n']; ip, ix = g['indptr'].tolist(), g['indices'].tolist()
    sat = [0] * n; color = [-1] * n; nbc = [set() for _ in range(n)]
    h = [(0, -int(deg[v]), v) for v in range(n)]; heapq.heapify(h); done = 0
    while done < n:
        s, d, v = heapq.heappop(h)
        if color[v] >= 0 or -s != sat[v]: continue
        used = {color[u] for u in ix[ip[v]:ip[v + 1]] if color[u] >= 0}
        c = 0
        while c in used: c += 1
        color[v] = c; done += 1
        for u in ix[ip[v]:ip[v + 1]]:
            if color[u] < 0 and c not in nbc[u]:
                nbc[u].add(c); sat[u] += 1; heapq.heappush(h, (-sat[u], -int(deg[u]), u))
    return color

if __name__ == '__main__':
    S = pd.read_pickle('selection.pkl'); Fo = pd.read_pickle('formulas.pkl').set_index('fid')
    m = engine.manifest(); te = m[m.split == 'test']; rows = []
    do_rescan = len(sys.argv) > 1
    for inst, sc in zip(te.instance, te.scale):
        g = engine.load(inst)
        t = time.perf_counter(); deg, _, _ = features(g, False, False); tf = time.perf_counter() - t
        t = time.perf_counter(); c = dsatur(g, deg); tl = time.perf_counter() - t
        rows.append((inst, sc, 'DSATUR', tf, tl, max(c) + 1))
        for mo in S.index:
            coef = Fo.loc[S.loc[mo, 'r2'], 'coef']
            t = time.perf_counter(); deg, cc, two = features(g, coef['cc'] != 0, coef['twohop'] != 0); tf = time.perf_counter() - t
            t = time.perf_counter(); c = greedy(g, coef, deg, cc, two); tl = time.perf_counter() - t
            rows.append((inst, sc, mo, tf, tl, max(c) + 1))
            if do_rescan and sc != 'large':
                t = time.perf_counter(); c2 = greedy_rescan(g, coef, deg, cc, two); tr = time.perf_counter() - t
                rows.append((inst, sc, mo + '_rescan', tf, tr, max(c2) + 1))
    d = pd.DataFrame(rows, columns=['instance', 'scale', 'alg', 'feat', 'loop', 'colors'])
    d.to_csv('timing_rescan.csv' if do_rescan else 'timing.csv', index=False); print('done')
