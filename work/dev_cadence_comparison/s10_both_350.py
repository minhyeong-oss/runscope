from pathlib import Path
import sys
import numpy as np,pandas as pd,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.signal import savgol_filter
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
sub='Subj10';run=99
p=pd.read_csv(br.POSE_ROOT/'Subj10_run99_side_10s_to_22s_mediapipe.csv')
f=p.source_frame_index.to_numpy()+1
cont=pd.read_csv(out/'dev_bilateral_assignments.csv').query("subject=='Subj10' and run==99").continuous.to_numpy(bool)
v=pd.read_csv(out/'multi_open_votes.csv').query("subject=='Subj10' and run==99")
at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
gap=(v.swap-v.keep).to_numpy()[k]
mask=(at>=0)&(abs(gap)>=19)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
q=p.copy()
for j in ['knee','ankle','heel','foot_index']:
 for a in ['x','y','z','visibility']:
    cols=[f'{s}_{j}_{a}' for s in ['left','right']]
    q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
from scipy.signal import find_peaks
dest=out/'s10_both_350';dest.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(4,2,sharex=True,sharey='row',figsize=(12,9),layout='constrained')
rows=[]
window=(f>=341)&(f<=370)
for col,side in enumerate(['left','right']):
    def components(pose):
        peaks,total,d=br.detect_contacts(pose,side)
        get=lambda name:br.interpolate_column(pose,name)
        hipx=(get('left_hip_x')+get('right_hip_x'))/2
        hipy=get(side+'_hip_y')
        raw=[d*(get(side+'_heel_x')-hipx),get(side+'_heel_y')-hipy,get(side+'_foot_index_y')-hipy]
        curves=savgol_filter(np.array([w*br.robust_z(a) for a,w in zip(raw,[.62,.25,.13])]),9,2)
        assert np.allclose(curves.sum(axis=0),total)
        return curves
    a=components(p);b=components(q)
    for row,key in enumerate(['000','100','110','111']):
        parts=np.stack([b[n] if bit=='1' else a[n] for n,bit in enumerate(key)])
        total=parts.sum(axis=0);pk=find_peaks(total,distance=round(.55*p.fps.iat[0]),prominence=.35)[0]
        dt=np.diff(pk)/p.fps.iat[0];valid=pk[:-1][(.45<=dt)&(dt<=1.2)]
        print(side,key,'peaks',f[pk][window[pk]],'valid',f[valid][window[valid]])
        rows.extend((side,key,f[n],p.source_time_s.iat[n]) for n in valid)
        ax=axes[row,col]
        for s,l,c in zip([parts[0],parts[1],total],['뒤꿈치 전방','뒤꿈치 수직','총점'],['#007d85','#b45016','#242424']):
            ax.plot(f[window],s[window],'.-',lw=1.3,label=l,color=c)
        ix=valid[window[valid]]
        ax.scatter(f[ix],total[ix],s=65,facecolors='white',edgecolors='black',zorder=4)
        for n in [350,361]:ax.axvline(n,color='#888',ls=':')
        ax.set_title(('왼발' if col==0 else '오른발')+' · '+['기존','전방만 보정','전방+수직 보정','19표 전체 보정'][row])
        ax.set_xticks([341,345,350,355,361,365,370])
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
fig.supxlabel('영상 프레임 · 빈 원은 보폭 간격 조건까지 통과한 후보')
fig.savefig(dest/'bilateral.png',dpi=155)
pd.DataFrame(rows,columns=['side','mode','frame','time']).to_csv(dest/'video_candidates.csv',index=False)
# Final reference lookup on existing development events, on video clock.
events=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99')
for fr in [350,361]:
    vt=p.source_time_s.iloc[np.searchsorted(f,fr)]
    for side in ['left','right']:
        times=events[events.side==side].video_clock_s.to_numpy()
        gt=times[np.argmin(abs(times-vt))]
        print(fr,side,vt,gt,1000*(vt-gt))
