from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','side'];cand=pd.read_csv(out/'dev_heelonly_prescore.csv')
dev=['Subj'+s for s in ['05','06','07','08','09','10','12']]
assert set(cand.subject)==set(dev)
pairs=[]
for key,g in cand.groupby(keys):
 old,new=[g[g.model==m].set_index('window_index_0based').time for m in ('base','heel')]
 for i,t in old.items():
    near=new.index[abs(new.index-i)<=6];assert len(near)<=1
    if len(near) and near[0]<i:
        j=near[0];assert sum(abs(old.index-j)<=6)==1
        pairs.append([*key,i,j,t,new[j],i-j])
pre=pd.DataFrame(pairs,columns=keys+['i','j','old','new','frames'])
pre.to_csv(out/'dev_advance_bias_prescore.csv',index=False)
audit=out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1'
refs=pd.read_csv(audit/'private_development_contacts.csv');ex=pd.read_csv(audit/'private_excluded_frames.csv')
rows=[];masked=0
for (s,run,side),g in pre.groupby(keys):
 exc=set(ex.query('subject==@s and run==@run').window_index_0based)
 candidates=cand.query('subject==@s and run==@run and side==@side')
 candidates=candidates[~candidates.window_index_0based.isin(exc)]
 gt=refs.query('subject==@s and run==@run and side==@side').video_clock_s.to_numpy()
 hits=[]
 for m in ['base','heel']:
    c=candidates[candidates.model==m];err=abs(c.time.to_numpy()[:,None]-gt);ok=err<=1/33+1e-9
    a,b=linear_sum_assignment(np.where(ok,err,10000));hits.append(dict(zip(c.window_index_0based.to_numpy()[a[ok[a,b]]],b[ok[a,b]])))
 for v in g.itertuples():
    if v.i in exc or v.j in exc:masked+=1;continue
    ts=np.array([v.old,v.new]);k=abs(ts[:,None]-gt).argmin(axis=1);oldhit=v.i in hits[0];newhit=v.j in hits[1]
    errors=(ts-gt[k[0]])*1000 if k[0]==k[1] else np.array([np.nan,np.nan])
    rows.append([s,run,side,v.i,v.j,v.frames,oldhit,newhit,*errors,k[0] if k[0]==k[1] else np.nan])
a=pd.DataFrame(rows,columns=keys+['i','j','frames','basehit','heelhit','old_ms','new_ms','ref_index'])
a['old_abs']=a.old_ms.abs();a['new_abs']=a.new_ms.abs()
a['delta']=a.new_abs-a.old_abs
a.to_csv(out/'dev_advance_bias_scored.csv',index=False)
def agg(g):
 return dict(n=len(g),unknown=g.old_ms.isna().sum(),early=(g.old_ms<0).sum(),late=(g.old_ms>0).sum(),old_signed=g.old_ms.median(),old_mae=g.old_abs.mean(),new_mae=g.new_abs.mean(),closer=(g.delta<0).sum(),farther=(g.delta>0).sum(),old_hit=g.basehit.sum(),new_hit=g.heelhit.sum(),gain=(~g.basehit&g.heelhit).sum(),loss=(g.basehit&~g.heelhit).sum())
def report(ix):
 return pd.DataFrame([dict(subject=s,side=f,**agg(ix[(ix.subject==s)&(ix.side==f)])) for s in dev for f in ['left','right']])
b=report(a);b.to_csv(out/'dev_advance_bias_byfoot.csv',index=False)
print(b.round(1).to_string(index=False));print(agg(a),'masked',masked,'raw',len(pre));print('range',a.old_abs.max(),'shared',a.dropna().duplicated(keys+['ref_index']).sum(),'late closer',sum((a.old_ms>0)&(a.delta<0)))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(2,3,figsize=(14,7),layout='constrained')
for row,foot in enumerate(['left','right']):
 g=b[b.side==foot];y=np.arange(7)
 ax=axs[row,0];ax.barh(y,-g.early,color='#4d70a0',label='원래 빠름');ax.barh(y,g.late,color='#b58132',label='원래 늦음');ax.axvline(0,color='gray',lw=.8);ax.set_xlabel('후보 쌍 수 (유보 제외)')
 for ax,l,h,title in [(axs[row,1],g.old_mae,g.new_mae,'평균 절대오차 (ms)'),(axs[row,2],100*g.old_hit/g.n,100*g.new_hit/g.n,'±1프레임 적중률 (%)')]:
    ax.barh(y-.18,l,height=.34,color='#9ca5ac',label='기존');ax.barh(y+.18,h,height=.34,color='#1c8379',label='앞당김');ax.set_xlabel(title)
 for ax in axs[row]:
    ax.set_yticks(y,[f'{v.subject[-2:]}번 · {v.n}건' for v in g.itertuples()]);ax.invert_yaxis();ax.legend(fontsize=8);ax.set_title('왼발' if foot=='left' else '오른발')
axs[0,1].sharex(axs[1,1]);axs[0,2].set_xlim(0,100);axs[1,2].set_xlim(0,100)
fig.savefig(out/'dev_advance_bias.png',dpi=150)
