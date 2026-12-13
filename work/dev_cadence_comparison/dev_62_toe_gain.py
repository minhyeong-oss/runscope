from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
s=pd.read_csv(out/'dev_22_signals_prescore.csv').set_index('id')
pairs=pd.read_csv(out/'dev_62_pairs_prescore.csv')
rows=[]
for a,b in pairs.itertuples(index=False):
    x,y=s.loc[a],s.loc[b]
    assert (x[['subject','run','side']]==y[['subject','run','side']]).all() and np.isfinite([x.toe,y.toe]).all() and x.toe!=y.toe
    hi,lo=(a,b) if x.toe>y.toe else (b,a)
    frames={int(x.frame),int(y.frame)}
    omit=(x.subject,x.run,x.side)==('Subj05',99,'right') and 427 in frames or (x.subject,x.run,x.side)==('Subj08',99,'right') and 513 in frames
    rows.append(dict(subject=x.subject,run=x.run,side=x.side,hi=hi,lo=lo,hi_frame=s.at[hi,'frame'],lo_frame=s.at[lo,'frame'],toe_diff=s.at[hi,'toe']-s.at[lo,'toe'],omit=omit))
p=pd.DataFrame(rows)
assert len(p)==62
p.to_csv(out/'dev_62_toe_gain_prescore.csv',index=False)
keys=['subject','run','side','i','j']
scores=s.reset_index().merge(pd.read_csv(out/'dev_advance_bias_scored.csv',usecols=keys+['old_abs','new_abs']),on=keys,validate='one_to_one').set_index('id')
gain=scores.old_abs-scores.new_abs
for role in ['hi','lo']:p['gain_'+role]=p[role].map(gain)
p['diff_ms']=p.gain_hi-p.gain_lo
assert p.diff_ms.notna().all()
p['result']=np.sign(p.diff_ms.round(6)).astype(int)
p.to_csv(out/'dev_62_toe_gain_scored.csv',index=False)
groups=['subject','run','side']
summary=[]
for lab,z in [('all',p),('retained',p[~p.omit])]:
    print(lab,'unique',len(set(z.hi)|set(z.lo)),'subjects',z.subject.unique(),'mean median',z.diff_ms.mean(),z.diff_ms.median())
    for k,g in z.groupby(groups):
        summary.append(dict(zip(groups,k),sample=lab,better=sum(g.result==1),tie=sum(g.result==0),worse=sum(g.result==-1)))
    print(z.result.value_counts())
    print('both worse but less',sum((z.result==1)&(z.gain_hi<0)))
summary=pd.DataFrame(summary)
print(summary.to_string(index=False))
font=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True,layout='constrained')
labels=list(p.groupby(groups).groups)
for ax,lab,title in zip(axes,['all','retained'],['전체 62쌍','05 run99 F427 · 08 run99 F513 제외']):
    q=summary[summary['sample']==lab].set_index(groups).reindex(labels).fillna(0)
    left=np.zeros(len(q))
    for col,name,c in [('better','발끝이 더 내려간 쪽이 유리','#116e70'),('tie','동일','#c4cbd0'),('worse','짝 보폭이 유리','#bc542e')]:
        v=q[col].to_numpy()
        ax.barh(range(len(q)),v,left=left,color=c,label=name)
        for i,n in enumerate(v):
            if n:ax.text(left[i]+n/2,i,str(int(n)),ha='center',va='center',color='black' if col=='tie' else 'white')
        left+=v
    ax.set(yticks=range(len(q)),yticklabels=[f'{s[-2:]}번 · run{r} · '+('오른발' if f=='right' else '왼발') for s,r,f in labels],title=title,xlabel='비교쌍 수',xlim=(0,17))
axes[0].invert_yaxis()
for ax in axes:ax.set_xlim(0,summary[['better','tie','worse']].sum(axis=1).max()+1)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(out/'dev_62_toe_gain.png',dpi=155)
