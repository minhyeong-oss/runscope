from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
cases=pd.read_csv(out/'s05_candidate_prescore.csv',usecols=['id','subject','side','run','start','visual'])
assert set(cases.id)=={15,69,81}
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
rows=[]
for ax,r in zip(axs,cases.itertuples()):
    assert r.subject=='Subj05' and r.side=='right' and r.run in (63,99)
    pose=pd.read_csv(br.POSE_ROOT/f'Subj05_run{r.run}_side_10s_to_22s_mediapipe.csv')
    get=lambda k:br.interpolate_column(pose,k)
    clk=pose.source_time_s.to_numpy()
    i=np.argmin(abs(clk-r.visual));j=np.argmin(abs(clk-r.start))
    modified=pose.copy()
    modified['right_hip_y']=(get('right_hip_y')+get('left_hip_y'))/2
    peaks,base,_=br.detect_contacts(pose,'right')
    assert j in peaks and abs(clk[j]-r.start)<1e-8
    k=np.flatnonzero(peaks==j).item()
    low=(peaks[k-1]+j)/2 if k else 0
    high=(peaks[k+1]+j)/2 if k+1<len(peaks) else len(clk)
    opts=np.arange(-4,6)
    ax.axvline(0,ls=':',color='#666')
    for q,label,color,marker in [(pose,'오른쪽 엉덩이','#ba622f','o'),(modified,'양쪽 엉덩이 중점','#007c86','s')]:
        pk,y,_=br.detect_contacts(q,'right')
        keep=pk[(pk>low)&(pk<high)]
        assert len(keep)==1
        sel=int(keep[0])
        yref=br.interpolate_column(q,'right_hip_y')
        vert=savgol_filter(.25*br.robust_z(get('right_heel_y')-yref)+.13*br.robust_z(get('right_foot_index_y')-yref),9,2)
        ax.plot(opts,y[i+opts],color=color,ls='-' if q is pose else '--',label=label)
        ax.scatter(sel-i,y[sel],marker=marker,s=105 if q is pose else 40,facecolors='none' if q is pose else color,edgecolors=color,zorder=4)
        rows.append(dict(id=r.id,reference=label,visual_frame=pose.source_frame_index.iloc[i]+1,selected_frame=pose.source_frame_index.iloc[sel]+1,selected_time=clk[sel],score0=y[i],score1=y[i+1],delta=y[i+1]-y[i],vertical_delta=vert[i+1]-vert[i]))
    ax.set(title=f'#{r.id} · run{r.run}',xlabel='영상 첫 접촉 기준 프레임',xticks=[-4,-2,0,1,3,5])
axs[0].set_ylabel('평활화된 후보 점수');axs[0].legend(fontsize=9)
fig.suptitle('엉덩이 기준을 바꾼 뒤의 후보 총점 · 원과 사각형은 검출된 피크')
fig.savefig(out/'s05_midhip_compare.png',dpi=160)
a=pd.DataFrame(rows);a.to_csv(out/'s05_midhip_prescore.csv',index=False)
force=pd.read_csv(out/'s05_ridge_scored.csv',usecols=['id','force'])
a=a.merge(force,on='id',validate='many_to_one');a['force_error_ms']=1000*(a.selected_time-a.force)
a.to_csv(out/'s05_midhip_scored.csv',index=False)
print(a.round(4).to_string(index=False))
