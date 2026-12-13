from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
settings={'Subj08':17,'Subj10':19,'Subj12':17}
q=pd.read_csv(out/'vote_gap_prescore.csv.gz')
q=q[q.subject.isin(settings)&q.threshold.isin([17,19,32])]
cols=['subject','run','window_index_0based']
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv')
q=q.merge(ex[cols].drop_duplicates().assign(exc=True),on=cols,how='left').query('exc.isna()')
gt=pd.read_csv(out/'multi_open_event_scores.csv')
votes=pd.read_csv(out/'multi_open_votes.csv')
tracks=pd.read_csv(out/'dev_bilateral_assignments.csv')
rows=[]
for (sub,run,side),g in gt[gt.subject.isin(settings)].groupby(['subject','run','side']):
    T=settings[sub]; v=votes.query('subject==@sub and run==@run').set_index('frame')
    c=tracks.query('subject==@sub and run==@run').set_index('frame').continuous
    times=g.video_clock_s.to_numpy()
    def match(t):
        z=q.query('subject==@sub and run==@run and side==@side and threshold==@t')
        e=z.time.to_numpy()[:,None]-times
        def assign(tol):
            ok=np.abs(e)<=tol+1e-9
            a,b=linear_sum_assignment(np.where(ok,abs(e),10000));return {j:(round(z.time.iloc[i]*33)+1,e[i,j]*1000) for i,j in zip(a,b) if ok[i,j]}
        hits=assign(1/33);near=assign(.14)
        assert all(near[j]==h for j,h in hits.items())
        return hits,near
    h0,n0=match(32);h1,n1=match(T)
    assert set(h0)==set(np.flatnonzero(g.base_hit))
    for j in sorted(set(h0)^set(h1)):
        gain=j in h1
        if sub!='Subj10' and gain:continue
        rec=dict(subject=sub,run=run,side=side,threshold=T,gt_s=times[j],result='복구' if gain else '손실')
        for label,n in [('old',n0),('new',n1)]:
            f,err=n.get(j,(np.nan,np.nan))
            rec[label+'_frame']=f;rec[label+'_error']=err
            if np.isfinite(f) and len(v.index[v.index<=f]):
                a=v.index[v.index<=f][-1];gap=v.at[a,'swap']-v.at[a,'keep']
                rec[label+'_open']=a;rec[label+'_gap']=gap
                rec[label+'_exchange']=bool((gap>0)^c.at[a]^c.at[f]) if abs(gap)>=T else False
        rows.append(rec)
s=pd.DataFrame(rows)
s['shift']=s.new_frame-s.old_frame
s['kind']=np.where(s.old_frame.isna(),'진입',np.where(s.new_frame.isna(),'이탈','이동'))
s=s.sort_values(['subject','run','side','gt_s']).reset_index(drop=True)
assert len(s)==31
print(s.groupby(['subject','run','side','result','kind']).size().to_string())
print(s[['subject','run','result','old_frame','new_frame','shift','old_gap','new_gap']].to_string(index=False))
s.to_csv(out/'vote_gap_31_cases.csv',index=False)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(13,12),sharey=True,layout='constrained')
for i,r in s.iterrows():
    for ax,fields in zip(axes,[('old_error','new_error'),('old_gap','new_gap')]):
        x,y=r[list(fields)].astype(float)
        ax.plot([x,y],[i,i],color='#a7afb4',lw=1.8)
        ax.scatter(x,i,s=60,facecolors='none',edgecolors='#604b85')
        ax.scatter(y,i,s=19,color='#007f73')
    if i and tuple(s.loc[i-1,['subject','run','side']])!=tuple(r[['subject','run','side']]):
        for ax in axes:ax.axhline(i-.5,c='#cbd3d4',lw=.7)
axes[0].axvspan(-1000/33,1000/33,color='#d9f3e7',zorder=0)
axes[0].set_xlabel('후보 − 힘판 (ms), 초록 음영 = ±1프레임')
axes[1].axvline(0,color='gray',ls=':',lw=.8)
for i,r in s.iterrows():axes[1].plot([-r.threshold,r.threshold],[i,i],color='#dce5ee',lw=7,zorder=0)
axes[1].set_xlabel('가장 최근 분리 장면의 교환표 − 유지표 (표)')
def fmt(v):return '—' if pd.isna(v) else f'F{int(v)}'
axes[0].set_yticks(s.index,[f"{r.subject[-2:]} · {r.run} {'좌' if r.side=='left' else '우'}   {fmt(r.old_frame)} → {fmt(r.new_frame)}   {r.result}" for r in s.itertuples()])
axes[0].invert_yaxis()
fig.suptitle('31개 착지 · ○ 기존 후보 위치, ● 보정 후 후보 위치\n— 같은 발 ±140 ms 안 대응 후보 없음')
fig.savefig(out/'vote_gap_31_cases.png',dpi=155)
