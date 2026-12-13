from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
p=Path(__file__).resolve().parent
t=pd.read_csv(p/'participants.csv')
fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True,layout='constrained')
for k,ax in zip([1,3],axes):
    for color,marker,model in [('#6b7582','o','A'),('#157a79','s','Twente'),('#be6624','^','Twente+Riglet')]:
        a=t[(t.frames==k)&(t.model==model)]
        ax.plot(a.subject.str.replace('Subj',''),a.F1,marker=marker,label=model,color=color)
    ax.set(xlabel='Held-out runner',title=f'+/-{k} native frame'+('s' if k>1 else ''),ylim=(0,1.02))
    ax.grid(axis='y',alpha=.18)
axes[0].set_ylabel('Landing event F1');axes[1].legend();fig.suptitle('All-frame landing detection / Twente development LOSO')
fig.savefig(p/'f1_by_participant.png',dpi=150)
