from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
data=pd.read_csv(p/'participants.csv')
people=sorted(data.subject.unique())
draw=np.random.default_rng(42).integers(0,len(people),(20000,len(people)))
models=['A','Riglet','Twente','Riglet+Twente']
def scores(model,k):
    df=data.query('model==@model and frames==@k').set_index('subject').loc[people]
    counts=df[['TP','FP','FN']].to_numpy()[draw].sum(axis=1)
    return 2*counts[:,0]/(2*counts[:,0]+counts[:,1]+counts[:,2])
rows=[]
for k in [1,3]:
    for m,ref in [('Riglet+Twente','A'),('Riglet+Twente','Twente'),('Riglet','A')]:
        lo,hi=np.quantile(scores(m,k)-scores(ref,k),[.025,.975])
        rows.append(dict(frames=k,model=m,reference=ref,lower=lo,upper=hi))
print(pd.DataFrame(rows).round(4));pd.DataFrame(rows).to_csv(p/'paired_bootstrap.csv',index=False)
pooled=pd.read_csv(p/'pooled.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
for ax,k in zip(axes,[1,3]):
    sub=pooled[pooled.frames==k].set_index('model').loc[models]
    bars=ax.bar(['A','Riglet','Twente','Riglet +\nTwente'],sub.F1,color=['#637084','#368482','#6090b2','#c57334'])
    ax.bar_label(bars,fmt='%.3f',padding=3);ax.set(title=f'+/-{k} frame'+('s' if k>1 else ''),ylim=(0,1))
axes[0].set_ylabel('Pooled same-foot event F1');fig.suptitle('Landing timing on seven Twente development runners');fig.savefig(p/'comparison.png',dpi=150)
