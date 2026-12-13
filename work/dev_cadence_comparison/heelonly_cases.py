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
for s,side in [('Subj12','left'),('Subj06','right')]:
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
pd.concat(signals).to_csv(out/'heelonly_cases_prescore.csv',index=False)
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
 gains=s=='Subj12'
 for k in sorted((new.keys()-old.keys()) if gains else (old.keys()-new.keys())):
    if gains:
        j=new[k];i=next((i for i,v in pairs.items() if v==j and i in a),None)
    else:
        i=old[k];j=pairs.get(i);j=j if j in b else None
    rows.append(dict(subject=s,run=run,event=k+1,gt=gt[k],a=i,b=j,oldF=frames[i] if i is not None else None,newF=frames[j] if j is not None else None,old_ms=(t[i]-gt[k])*1000 if i is not None else None,new_ms=(t[j]-gt[k])*1000 if j is not None else None,shift=(j-i) if None not in (i,j) else None,forward_gain=x[j]-x[i] if None not in (i,j) else None,vertical_gain=(y[j]+z[j])-(y[i]+z[i]) if None not in (i,j) else None))
df=pd.DataFrame(rows);print(df.round(3).to_string(index=False));df.to_csv(out/'heelonly_cases_scored.csv',index=False)
for s,g in df.groupby('subject'):
 assert len(g)==(7 if s=='Subj12' else 5)
 fig,axs=plt.subplots((len(g)+1)//2,2,figsize=(12,2.5*((len(g)+1)//2)),sharex=True,layout='constrained')
 for ax,r in zip(axs.flat,g.itertuples()):
    side,a,b,pairs,t,frames,x,y,z,total,hp=cases[s,r.run]
    ax.axvspan(-1000/33,1000/33,color='#ecf3ed');ax.axvline(0,color='#666',ls=':')
    for series,c,name in [(x,'#20739b','Heel forward'),(y+z,'#bc8830','Vertical (heel + toe)'),(total,'#383d48','Original total')]:
        ax.plot((t-r.gt)*1000,series,color=c,label=name)
    for q,series,c,m in [(r.a,total,'#383d48','o'),(r.b,x,'#20739b','D')]:
        if pd.notna(q):
            q=int(q);ax.scatter((t[q]-r.gt)*1000,series[q],c=c,marker=m,s=68,zorder=5)
    fstr=lambda v: 'none' if pd.isna(v) else 'F'+str(int(v))
    ax.set(xlim=(-200,200),title=f'run{r.run} · event {r.event}   |   {fstr(r.oldF)} → {fstr(r.newF)}',xlabel='ms from force contact',ylabel='Score')
 for ax in axs.flat[len(g):]:ax.set_visible(False)
 fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
 fig.savefig(out/f'heelonly_cases_{s}.png',dpi=155);plt.close(fig)
