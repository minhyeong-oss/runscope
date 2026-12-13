from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
pre=pd.read_csv(out/'advance05_06_prescore.csv')
assert len(pre)==43 and set(pre.subject)=={'Subj05','Subj06'} and (pre.newF<pre.oldF).all()
candidates=pd.read_csv(out/'dev_heelonly_prescore.csv').query("side=='right' and subject in ['Subj05','Subj06']").copy()
candidates['frame']=np.rint(candidates.time*33).astype(int)+1
audit=out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1'
refs=pd.read_csv(audit/'private_development_contacts.csv');ex=pd.read_csv(audit/'private_excluded_frames.csv')
rows=[]
for (s,r),g in pre.groupby(['subject','run']):
 c=candidates.query('subject==@s and run==@r')
 c=c[~c.window_index_0based.isin(ex.query('subject==@s and run==@r').window_index_0based)]
 gt=refs.query("subject==@s and run==@r and side=='right'").video_clock_s.to_numpy()
 hits={}; times={};used=set()
 for m in ['base','heel']:
    cm=c[c.model==m].set_index('frame');times[m]=cm.time.to_dict()
    err=abs(cm.time.to_numpy()[:,None]-gt);ok=err<=1/33+1e-9
    a,b=linear_sum_assignment(np.where(ok,err,10000));hits[m]=dict(zip(cm.index[a[ok[a,b]]],b[ok[a,b]]))
 for v in g.itertuples():
    t=np.array([times['base'][v.oldF],times['heel'][v.newF]])
    k=np.argmin(abs(t[:,None]-gt),axis=1)
    if k[0]!=k[1]:
        assert v.oldF not in hits['base'] and v.newF not in hits['heel']
        print('ambiguous',s,r,v.oldF,v.newF,k+1,(t[:,None]-gt[k])*1000)
        rows.append((s,r,v.oldF,v.newF,None,*[np.nan]*5,'둘 다 미적중','판단 유보'))
        continue
    if k[0] in used:print('shared nearest',s,r,v.oldF,k[0]+1)
    used.add(k[0]);err=(t-gt[k[0]])*1000
    h=[v.oldF in hits['base'],v.newF in hits['heel']]
    assert np.array_equal(h,abs(err)<=1000/33+1e-6)
    status=['둘 다 미적중','복구','손실','둘 다 적중'][2*int(h[0])+int(h[1])]
    delta=abs(err[1])-abs(err[0])
    rows.append((s,r,v.oldF,v.newF,k[0]+1,*err,*abs(err),delta,status,'가까워짐' if delta< -1e-8 else '멀어짐' if delta>1e-8 else '동일'))
a=pd.DataFrame(rows,columns=['subject','run','oldF','newF','event','old_ms','new_ms','old_abs','new_abs','delta','status','change'])
a.to_csv(out/'advance_absolute_scored.csv',index=False)
print(a.groupby(['subject','status','change']).size());print(a.groupby('subject')[['old_abs','new_abs']].mean());print(a.query("status=='둘 다 적중' and change=='멀어짐'").round(2).to_string(index=False));print(a[['old_abs','new_abs']].max())
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,2,figsize=(16,10),layout='constrained',sharex=True)
for ax,(s,g) in zip(axs,a.groupby('subject')):
 g=g.sort_values(['run','oldF']).reset_index(drop=True)
 ax.axvspan(0,1000/33,color='#e7f2ed');ax.axvline(1000/33,color='#777',ls=':')
 for i,v in g.iterrows():
    if pd.isna(v.delta):
        ax.text(3,i,'같은 접지 식별 불확실',va='center',fontsize=8)
        continue
    col='#007969' if v.delta<0 else '#b34f31'
    ax.plot([v.old_abs,v.new_abs],[i,i],color=col);ax.scatter(v.old_abs,i,facecolor='white',edgecolor=col);ax.scatter(v.new_abs,i,color=col,marker='D',s=23)
 ax.set(yticks=g.index,yticklabels=[f'{v.run} · F{v.oldF}→{v.newF} · {v.status}' for v in g.itertuples()],xlabel='같은 힘판 접지와의 절대오차 (ms)',title=f'{s[-2:]}번 오른발 ({len(g)}건)')
 ax.invert_yaxis();ax.tick_params(axis='y',labelsize=8)
fig.suptitle('원 = 기존 후보, 마름모 = 앞당긴 후보   |   초록 = 가까워짐, 주황 = 멀어짐   |   음영 = ±1프레임 적중')
fig.savefig(out/'advance_absolute.png',dpi=155)
