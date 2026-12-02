import pandas as pd, sys
d=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else 'timing.csv'); d['tot']=d.feat+d.loop
C=pd.read_csv('seq_test_colors.csv',index_col=0)
ds=d[d.alg=='DSATUR'].set_index('instance')
for a in ['Claude','DeepSeek','GPT-4o','GPT-5.1','LLaMA']:
    x=d[d.alg==a].set_index('instance'); assert (x.colors==C.loc[x.index,a]).all()
    L=x.scale=='large'
    print(a,'tot/DSATUR %.1f'%(x.tot.mean()/ds.tot.mean()),'loop/DSATUR %.1f'%(x.loop.mean()/ds.loop.mean()),'large tot %.0f ms'%(1000*x[L].tot.mean()),'large feat %.0f ms'%(1000*x[L].feat.mean()))
print('DSATUR large %.0f ms'%(1000*ds[ds.scale=='large'].tot.mean()))
r=d[d.alg.str.endswith('_rescan')]
if len(r):
    for a in ['Claude','DeepSeek','GPT-4o','GPT-5.1','LLaMA']:
        x=r[r.alg==a+'_rescan'].set_index('instance'); x['tot']=x.feat+x.loop
        print(a,'rescan/DSATUR %.1f'%(x.tot.mean()/ds.loc[x.index].tot.mean()))
