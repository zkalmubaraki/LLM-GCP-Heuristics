import numpy as np, pickle, pandas as pd
FE=['sat','deg','ucn','cc','twohop']
rng=np.random.default_rng(2026); F=[]
for i in range(100):
    c=rng.uniform(-1,1,5); F.append((f'U|{i}',dict(zip(FE,c))))
for i in range(100):
    c=rng.uniform(-1,1,5); c[0]=np.abs(c[1:]).max()+rng.uniform(0,1)  # saturation largest in magnitude
    F.append((f'L|{i}',dict(zip(FE,c))))
for i in range(100):
    c=rng.uniform(-1e-3,1e-3,5); c[0]=1.0; F.append((f'D|{i}',dict(zip(FE,c))))
H=[('H|sat',{'sat':1}),('H|sat_deg',{'sat':1,'deg':0.001}),('H|sat_ucn',{'sat':1,'ucn':0.001}),('H|deg',{'deg':1}),
   ('H|ucn',{'ucn':1}),('H|all1',{f:1 for f in FE})]
F+=H
S=pd.read_pickle('selection.pkl'); Fo=pd.read_pickle('formulas.pkl').set_index('fid')
rng=np.random.default_rng(2026)
for mo in S.index:
    base=Fo.loc[S.loc[mo,'r2'],'coef']
    for k in range(50):
        z=rng.normal(0,0.35,5); F.append((f'P|{mo}|{k}',{f:base[f]*np.exp(z[i]) for i,f in enumerate(FE)}))
pickle.dump(F,open('F_ctrl.pkl','wb')); print(len(F))
