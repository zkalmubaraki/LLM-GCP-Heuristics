import engine, numpy as np, pandas as pd, time
from multiprocessing import Pool
def run(inst):
    g=engine.load(inst); out={}
    for name,fn in [('DSATUR',engine.dsatur),('FirstFit',engine.first_fit),('WelshPowell',engine.welsh_powell),
                    ('HAND_satdeg',lambda g: engine.color_linear(g,{'sat':1,'deg':0.001}))]:
        c=fn(g); assert engine.valid(g,c),(inst,name); out[name]=engine.ncolors(c)
    for t in ['minP']:
        if g['n']<=5000:
            c=engine.rlf(g,t); assert engine.valid(g,c); out['RLF']=engine.ncolors(c)
    return inst,out
if __name__=='__main__':
    m=engine.manifest(); t=time.time()
    with Pool(2) as p: res=dict(p.imap_unordered(run, m.instance))
    d=pd.DataFrame(res).T; d.index.name='instance'; d=d.join(m.set_index('instance'))
    d.to_csv('baselines.csv'); print(round(time.time()-t))
    te=d[d.split=='test']
    print(te.groupby('scale')[['DSATUR','RLF','FirstFit','WelshPowell','HAND_satdeg']].mean().round(2))
    print('hand==dsatur all', (d.HAND_satdeg==d.DSATUR).all(), (te.HAND_satdeg==te.DSATUR).all())
