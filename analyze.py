import pandas as pd,numpy as np
rng=np.random.default_rng(0)
d=pd.concat([pd.read_csv(f'results/per_item_back{b}.csv') for b in (0,28,56)])
def wape(g): return g.abs_err.sum()/g.sales_sum.sum()
rows=[]
for (h,),g in d.groupby(['history']):
    for m,gm in g.groupby('model'):
        rows.append((h,m,wape(gm),gm.rmsse.mean()))
print(pd.DataFrame(rows,columns=['hist','model','WAPE','RMSSE']).round(3).to_string())
# segments at hist 84 (ref)
d['vol']=pd.qcut(d.groupby(['back','item_id']).mean_sales.transform('mean'),3,labels=['low','mid','high'])
d['zr']=pd.qcut(d.groupby(['back','item_id']).zero_rate.transform('mean').rank(method='first'),3,labels=['smooth','mid','intermittent'])
out=[]
for seg in ['vol','zr']:
  for s,gs in d.groupby(seg,observed=True):
    for h,gh in gs.groupby('history'):
      p=gh.pivot_table(index=['back','item_id'],columns='model',values=['abs_err','sales_sum','rmsse'])
      # paired bootstrap on RMSSE diff gbm - ma
      df=(p['rmsse']['global_lgbm']-p['rmsse']['moving_avg']).dropna().values
      bs=[rng.choice(df,len(df)).mean() for _ in range(500)]
      w=lambda m:p['abs_err'][m].sum()/p['sales_sum'][m].sum()
      out.append((seg,s,h,round(w('moving_avg'),3),round(w('global_lgbm'),3),round(p['rmsse']['moving_avg'].mean(),3),round(p['rmsse']['global_lgbm'].mean(),3),round(df.mean(),3),round(np.percentile(bs,2.5),3),round(np.percentile(bs,97.5),3)))
o=pd.DataFrame(out,columns=['seg','level','hist','wape_ma','wape_gbm','rmsse_ma','rmsse_gbm','diff','lo','hi'])
o.to_csv('results/segments.csv',index=False)
print(o.to_string())
