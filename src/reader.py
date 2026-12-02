"""Uniform formula reader (Section 3.4): one rule for every answer.

For each 'Formula:' block (up to the tie-breaking rule): remove LaTeX markup,
join lines, expand aliases defined by the model in the same answer, map
feature names to the five features, parse with sympy and check linearity.
An answer is a format violation if any of its formulas is not written as plain
arithmetic on the 'Formula:' line itself.
"""
import json, re, glob, os
import sympy as sp

FEAT = ['sat', 'deg', 'ucn', 'cc', 'twohop']
SYM = {f: sp.Symbol(f) for f in FEAT}
CANON = [  # longest names first
    (r'number_of_uncolored_neighbors', 'ucn'), (r'num_uncolored_neighbors', 'ucn'),
    (r'uncolored_neighbors', 'ucn'), (r'local_clustering_coefficient', 'cc'),
    (r'clustering_coefficient', 'cc'), (r'two_hop_neighbors', 'twohop'),
    (r'two_hop', 'twohop'), (r'saturation', 'sat'), (r'degree', 'deg'),
]

def content(path):
    return json.load(open(path))['choices'][0]['message']['content']

def strip_latex(s):
    s = s.replace('\\[', ' ').replace('\\]', ' ').replace('\\(', ' ').replace('\\)', ' ')
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\mathrm\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\operatorname\{([^}]*)\}', r'\1', s)
    s = s.replace('\\cdot', '*').replace('\\times', '*').replace('\\,', ' ').replace('\\;', ' ')
    s = s.replace('\\!', '').replace('\\quad', ' ').replace('\\left', '').replace('\\right', '')
    s = s.replace('\\_', '_').replace('$', ' ').replace('`', ' ').replace('**', '')
    s = s.replace('−', '-').replace('×', '*').replace('·', '*')
    return s

def aliases(text):
    """name(v) = feature(v) definitions written by the model."""
    out = {}
    for m in re.finditer(r'([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*v\s*\)\s*(?:=|:=|:)\s*([A-Za-z_]+)\s*\(\s*v\s*\)', strip_latex(text)):
        a, full = m.group(1), m.group(2)
        for pat, f in CANON:
            if re.fullmatch(pat, full):
                if a not in ('score',):
                    out[a] = f
    return out

def to_expr(s, al):
    s = strip_latex(s)
    s = re.sub(r'^.*?score\s*\(\s*v\s*\)\s*=', '', s, flags=re.S) if re.search(r'score\s*\(\s*v\s*\)\s*=', s) else s
    for a, f in sorted(al.items(), key=lambda x: -len(x[0])):
        s = re.sub(r'\b' + re.escape(a) + r'\s*\(\s*v\s*\)', f'__{f}__', s)
    for pat, f in CANON:
        s = re.sub(r'\b' + pat + r'\s*\(\s*v\s*\)', f'__{f}__', s)
    for f in FEAT:
        s = re.sub(r'\b' + f + r'\s*\(\s*v\s*\)', f'__{f}__', s)
    s = re.sub(r'__(\w+?)__', r'\1', s)
    s = re.sub(r'\s+', ' ', s).strip().rstrip('.').strip()
    return s

def parse(expr):
    loc = dict(SYM)
    e = sp.sympify(expr, locals=loc)
    free = {str(x) for x in e.free_symbols}
    allowed = free <= set(FEAT)
    poly_ok = allowed and all(sp.diff(e, SYM[f], 2) == 0 for f in FEAT) and \
        all(sp.diff(e, SYM[a], SYM[b]) == 0 for a in FEAT for b in FEAT if a != b)
    lin = bool(allowed and poly_ok and e.is_polynomial(*SYM.values()))
    coef = {f: float(e.coeff(SYM[f])) for f in FEAT} if lin else None
    return e, lin, coef

def blocks(text):
    """Text of each 'Formula:' block up to the tie-breaking rule."""
    out = []
    for m in re.finditer(r'Formula\s*\**\s*:', text):
        rest = text[m.end():]
        end = re.search(r'\n\s*[-*]*\s*\**\s*Tie[- ]?break', rest, flags=re.I)
        nxt = re.search(r'\n\s*(?:#+\s*)?\**\s*(?:Heuristic|Variant)\b', rest)
        cut = min([x.start() for x in (end, nxt) if x] + [len(rest)])
        out.append(rest[:cut])
    return out

def read_answer(path):
    text = content(path); al = aliases(text); res = []; violation = False
    for b in blocks(text):
        lines=[l for l in b.split('\n') if l.strip().strip('*').strip()]
        first = lines[0].replace('`','').strip().strip('*').strip() if lines else ''
        cont = any(re.match(r'^\s*[+\-−]', l) for l in lines[1:])
        plain_line = (not cont) and bool(re.search(r'score\s*\(\s*v\s*\)\s*=\s*\S', first)) and '\\' not in first and '$' not in first
        if plain_line:
            expr_src = first
            # formula must be fully on the line with recognised feature names
            try:
                ex = to_expr(first, {})
                parse(ex); expr_src = first
            except Exception:
                plain_line = False
        if not plain_line:
            violation = True
            # multi-line / LaTeX: take the score definition inside the block
            body = strip_latex(b)
            m = re.search(r'score\s*\(\s*v\s*\)\s*=(.*)', body, flags=re.S)
            seg = m.group(1) if m else body
            seg = re.split(r'\n\s*\n', seg.strip())[0]
            expr_src = 'score(v) = ' + seg
        ex = to_expr(expr_src, al)
        try:
            e, lin, coef = parse(ex)
            res.append(dict(expr=str(e), linear=lin, coef=coef, err=None))
        except Exception as err:
            res.append(dict(expr=ex, linear=False, coef=None, err=str(err)[:80]))
    return res, violation

def all_answers(root):
    rows = []
    for st in ['trial1', 'refine1', 'refine2b']:
        for m in ['Claude', 'DeepSeek', 'GPT-4o', 'GPT-5.1', 'LLaMA']:
            for r in range(1, 6):
                p = f'{root}/{st}/{m}/run_{r}.json'
                fs, viol = read_answer(p)
                for i, f in enumerate(fs):
                    rows.append(dict(stage=st, model=m, run=r, idx=i, violation=viol, **f))
    return rows

if __name__ == '__main__':
    import pandas as pd
    d = pd.DataFrame(all_answers(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'llm_outputs')))
    print(len(d), d.linear.sum())
    print(d.groupby(['stage', 'model']).size().unstack())
    v = d.groupby(['stage', 'model', 'run']).violation.first()
    print('violations', v.sum(), v[v].reset_index().groupby('model').size().to_dict())
    pd.set_option('display.width',250); pd.set_option('display.max_colwidth',150)
    print(d[~d.linear][['stage', 'model', 'run', 'idx', 'expr','err']])
    d.to_pickle('formulas.pkl')
