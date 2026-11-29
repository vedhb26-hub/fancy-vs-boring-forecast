import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=pd.concat([pd.read_csv(f'results/per_item_back{b}.csv') for b in (0,28,56)])
r=[]
for h,g in d.groupby('history'):
    for m,gm in g.groupby('model'):
        r.append((h,m,gm.abs_err.sum()/gm.sales_sum.sum(),gm.rmsse.mean()))
r=pd.DataFrame(r,columns=['h','m','wape','rmsse'])
fig,ax=plt.subplots(1,2,figsize=(9,3.6))
for a,c,t in zip(ax,['wape','rmsse'],['WAPE (lower is better)','RMSSE (lower is better)']):
    for m,col in [('moving_avg','tab:blue'),('global_lgbm','tab:orange'),('seasonal_naive','gray')]:
        s=r[r.m==m].sort_values('h'); a.plot(range(4),s[c],marker='o',label=m,color=col)
    a.set_xticks(range(4)); a.set_xticklabels([28,56,84,365]); a.set_xlabel('days of history'); a.set_title(t)
ax[0].legend(); plt.suptitle('Same forecasts, two scores, two different winners'); plt.tight_layout(); plt.savefig('plot.svg')
