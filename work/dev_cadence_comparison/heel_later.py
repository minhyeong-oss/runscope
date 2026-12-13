from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
p=pd.read_csv(out/'dev_heelonly_prescore.csv');keys=['subject','run','side']
assert set(p.subject)=={'Subj'+n for n in ['05','06','07','08','09','10','12']}
rows=[]
for key,g in p.groupby(keys):
 a,b=[g[g.model==m].set_index('window_index_0based').time for m in ['base','heel']]
 used=set()
 for i,t in a.items():
    near=b.index[abs(b.index-i)<=6];assert len(near)<=1
    j=near[0] if len(near) else i
    if len(near):assert j not in used;used.add(j)
    k=max(i,j)
    rows.append([*key,'later',k,b[j] if j>i else t])
 for j in sorted(set(b.index)-used):rows.append([*key,'extra',j,b[j]])
q=pd.concat([p,pd.DataFrame(rows,columns=p.columns)],ignore_index=True)
assert not q.duplicated(keys+['model','window_index_0based']).any()
q.to_csv(out/'heel_later_prescore.csv',index=False)
audit=out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1'
gt=pd.read_csv(audit/'private_development_contacts.csv');ex=pd.read_csv(audit/'private_excluded_frames.csv')
q=q.merge(ex[['subject','run','window_index_0based']].assign(skip=True),how='left',validate='many_to_one')
q=q[q.skip.isna()]
rows=[];focus=[]
for key,g in gt.groupby(keys):
 s,r,side=key; v=q.query('subject==@s and run==@r and side==@side');hits={};counts={}
 for m in ['base','heel','later','plus']:
    pred=v[v.model.isin(['later','extra'] if m=='plus' else [m])].sort_values('time')
    assert pred.time.is_unique
    err=abs(pred.time.to_numpy()[:,None]-g.video_clock_s.to_numpy());ok=err<=1/33+1e-9
    x,y=linear_sum_assignment(np.where(ok,err,10000))
    hits[m]=set(y[ok[x,y]]);counts[m]=len(pred)
    rows.append([*key,m,len(g),len(pred),len(hits[m]),len(hits[m]-hits['base']),len(hits['base']-hits[m])])
 for m in ['later','plus']:
    for n in sorted(hits['base']^hits['heel']):
        focus.append([*key,n+1,'gain' if n in hits['heel'] else 'loss',m,n in hits[m]])
a=pd.DataFrame(rows,columns=keys+['mode','truth','pred','tp','gain','loss'])
def agg(keys):
 b=a.groupby(keys)[['truth','pred','tp','gain','loss']].sum()
 b['f1']=2*b.tp/(b.truth+b.pred)
 return b
total=agg('mode');assert total.loc['base','tp']==241 and total.loc['heel','tp']==281
per=agg(['subject','side','mode']);per.to_csv(out/'heel_later_byfoot.csv')
total.to_csv(out/'heel_later_total.csv');print(total.to_string())
f=pd.DataFrame(focus,columns=keys+['event','old_change','mode','hit'])
print(f.query("(subject=='Subj12' and side=='left' and old_change=='gain') or (subject=='Subj06' and side=='right' and old_change=='loss')").groupby(['subject','mode']).hit.agg(['size','sum']))
print(per.xs('later',level='mode').round(3))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(2,2,figsize=(12,7),sharex=True,layout='constrained')
for col,side in enumerate(['left','right']):
 sub=per.xs(side,level='side')
 for dx,(m,label,c) in enumerate([('base','기존','#8a929d'),('heel','전방 단독','#7395bf'),('later','늦을 때만','#147b70'),('plus','늦을 때만 + 새 후보','#ca8f42')]):
    b=sub.xs(m,level='mode');x=np.arange(len(b));axs[0,col].bar(x+(dx-1.5)*.2,b.f1,.2,color=c,label=label)
 ax=axs[1,col];b=sub.xs('later',level='mode')
 for k,color,sgn in [('gain','#147b70',1),('loss','#bd614a',-1)]:
    ax.bar(x,b[k]*sgn,color=color,label='복구' if sgn==1 else '손실')
    for j,n in enumerate(b[k]):ax.text(j,(n+.3)*sgn,str(n),ha='center',va='bottom' if sgn==1 else 'top')
 ax.axhline(0,color='gray',lw=.8);ax.set_ylim(-max(4,per.xs('later',level='mode').loss.max()+2),per.xs('later',level='mode').gain.max()+4)
 axs[0,col].set(ylim=(0,1),title=['왼발','오른발'][col],ylabel='착지 F1 (±1프레임)')
 ax.set(xticks=x,xticklabels=[i[-2:] for i in b.index],xlabel='참가자',ylabel='늦을 때만 · 기존 대비 건수');ax.legend()
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4)
fig.savefig(out/'heel_later_byfoot.png',dpi=150)
