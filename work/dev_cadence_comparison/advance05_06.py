from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.signal import savgol_filter,find_peaks
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
saved=pd.read_csv(out/'dev_heelonly_prescore.csv')
cases={};signals=[]
for s,side in [('Subj05','right'),('Subj06','right')]:
 for run in [63,81,99]:
    pose=pd.read_csv(br.POSE_ROOT/f'{s}_run{run}_side_10s_to_22s_mediapipe.csv')
    get=lambda k:br.interpolate_column(pose,k)
    peaks,total,direction=br.detect_contacts(pose,side)
    smooth=lambda v,w:savgol_filter(w*br.robust_z(v),9,2)
    x=smooth(direction*(get(side+'_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),.62)
    y=smooth(get(side+'_heel_y')-get(side+'_hip_y'),.25)
    z=smooth(get(side+'_foot_index_y')-get(side+'_hip_y'),.13)
    assert np.allclose(total,x+y+z)
    hp=find_peaks(x,distance=18,prominence=.35)[0]
    keep=lambda ix:ix[:-1][(np.diff(ix)/33>=.45)&(np.diff(ix)/33<=1.20)]
    a,b=keep(peaks),keep(hp)
    for mode,ix in [('base',a),('heel',b)]:
        vals=saved.query('subject==@s and side==@side and run==@run and model==@mode');assert np.array_equal(ix,vals.window_index_0based)
    t=pose.source_time_s.to_numpy();frames=pose.source_frame_index.to_numpy()+1
    # Pair near-coincident peaks before consulting reference events.
    pairs={i:int(js[0]) for i in a if len(js:=b[abs(b-i)<=6])==1}
    assert len(set(pairs.values()))==len(pairs)
    cases[s,run]=(side,a,b,pairs,t,frames,x,y,z,total,hp)
    signals.append(pd.DataFrame(dict(subject=s,side=side,run=run,frame=frames,base=np.isin(np.arange(len(t)),a),heel=np.isin(np.arange(len(t)),b),forward=x,heel_y=y,toe_y=z,total=total)))
pd.concat(signals).to_csv(out/'advance05_06_signals.csv',index=False)
pairs_pre=[]
for (sid,run),(_,a,b,pairs,t,frames,x,y,z,total,_) in cases.items():
 for i,j in pairs.items():
    if j<i:pairs_pre.append(dict(subject=sid,run=run,oldF=frames[i],newF=frames[j],advance=i-j,dx=x[j]-x[i],dv=(y[j]+z[j])-(y[i]+z[i])))
pre=pd.DataFrame(pairs_pre)
pre.to_csv(out/'advance05_06_prescore.csv',index=False)
audit=root/'work/landing_blind_study_v2/private/twente_development_tolerance_v1'
truth=pd.read_csv(audit/'private_development_contacts.csv')
ex=pd.read_csv(audit/'private_excluded_frames.csv')
rows=[]
for (s,run),(side,a,b,pairs,t,frames,x,y,z,total,hp) in cases.items():
 excluded=ex.query('subject==@s and run==@run').window_index_0based
 a=a[~np.isin(a,excluded)];b=b[~np.isin(b,excluded)]
 gt=truth.query('subject==@s and side==@side and run==@run').video_clock_s.to_numpy()
 def match(ix):
    err=abs(t[ix,None]-gt);ok=err<=1/33+1e-9
    u,v=linear_sum_assignment(np.where(ok,err,10000))
    return {j:ix[i] for i,j in zip(u,v) if ok[i,j]}
 old,new=match(a),match(b)
 gains=s=='Subj05'
 for k in sorted((new.keys()-old.keys()) if gains else (old.keys()-new.keys())):
    if gains:
        j=new[k];i=next((i for i,v in pairs.items() if v==j and i in a),None)
    else:
        i=old[k];j=pairs.get(i);j=j if j in b else None
    rows.append(dict(subject=s,run=run,event=k+1,gt=gt[k],a=i,b=j,oldF=frames[i] if i is not None else None,newF=frames[j] if j is not None else None,old_ms=(t[i]-gt[k])*1000 if i is not None else None,new_ms=(t[j]-gt[k])*1000 if j is not None else None,shift=(j-i) if None not in (i,j) else None,forward_gain=x[j]-x[i] if None not in (i,j) else None,vertical_gain=(y[j]+z[j])-(y[i]+z[i]) if None not in (i,j) else None))
events=pd.DataFrame(rows)
print('all changes',events.groupby(['subject','shift'],dropna=False).size())
focus=events[events['shift']<0].merge(pre,on=['subject','run','oldF','newF'],validate='one_to_one')
assert np.allclose(focus.dx,focus.forward_gain) and np.allclose(focus.dv,focus.vertical_gain)
focus.to_csv(out/'advance05_06_scored.csv',index=False)
print(focus.groupby('subject')[['advance','dx','dv']].agg(['min','median','max']))
print(focus.groupby(['subject','run','advance']).size())
g=focus[focus.subject=='Subj05'];l=focus[focus.subject=='Subj06']
similar=[]
for a in g.itertuples():
 for b in l.itertuples():
    if a.advance==b.advance:
        similar.append((np.hypot(a.dx-b.dx,a.dv-b.dv),a.run,a.event,a.dx,a.dv,b.run,b.event,b.dx,b.dv))
print('nearest',min(similar))
from matplotlib import font_manager
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,3,figsize=(13,9),sharey=True,layout='constrained')
focus=focus.sort_values(['subject','run','event']).reset_index(drop=True)
for ax,key,title in zip(axs,['advance','dx','dv'],['앞당긴 프레임 수','전방 점수 변화','수직 점수 변화']):
 for label,c in [('Subj05','#117e78'),('Subj06','#be593e')]:
    v=focus[focus.subject==label];ax.barh(v.index,v[key],color=c,height=.65)
 ax.axhline(len(g)-.5,color='#888');ax.grid(axis='x',alpha=.2);ax.set_title(title)
axs[0].set_yticks(focus.index,[f'{r.subject[-2:]}번 · run{r.run} · 접지 {r.event}' for r in focus.itertuples()]);axs[0].invert_yaxis()
fig.suptitle('오른발 · 전방 단독 후보를 앞당긴 보폭\n초록: 05번 복구   |   주황: 06번 손실   |   변화량 = 앞당긴 후보 점수 − 기존 후보 점수')
fig.savefig(out/'advance05_06_each.png',dpi=150)
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
for (sub,n),v in focus.groupby(['subject','advance']):
 ax.scatter(v.dx,v.dv,color='#117e78' if sub=='Subj05' else '#be593e',marker={1:'o',2:'s',3:'^',4:'D',5:'P',6:'X'}[n],alpha=.8,s=65,label=f'{sub[-2:]}번 {n}프레임 ({len(v)}건)')
ax.set(xlabel='전방 점수 변화',ylabel='수직 점수 변화',title='앞당긴 두 피크의 점수 변화 · 점 하나가 한 보폭');ax.legend()
fig.savefig(out/'advance05_06_overlap.png',dpi=150)
