from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'per_stride.csv')
fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained',gridspec_kw={'width_ratios':[1.65,1]})
for m,c in [('Timing','#797979'),('Ridge','#397ab0'),('TCN','#ad6818'),('Hybrid','#087768')]:
    v=d[d.model==m].groupby('subject').error_ms.mean()
    ax[0].plot(v.index.str[-2:],v,marker='o',label=m,color=c)
ax[0].axhline(0,color='#333',lw=.8);ax[0].set(xlabel='Held-out runner',ylabel='Mean signed error (ms)   /   positive = late',title='Force-referenced landing timing');ax[0].legend(ncol=2)
v=d[d.model=='Hybrid'].error_ms.abs()
a=[sum(v<=1000/33),sum((v>1000/33)&(v<=2000/33)),sum(v>2000/33)]
b=ax[1].bar(['Within 1','1 to 2','Beyond 2'],a,color=['#087768','#d28330','#65768b'])
ax[1].bar_label(b);ax[1].set(xlabel='Absolute error (native frames)',ylabel='Matched strides',ylim=(0,360),title='Hybrid: 460 development strides')
fig.savefig(p/'development_landing.png',dpi=150)
