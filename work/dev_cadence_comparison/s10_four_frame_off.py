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
dest=out/'s10_four_frame_off';dest.mkdir(exist_ok=True)
change=(f>=350)&(f<=353)
assert mask[change].all() and change.sum()==4
off=q.copy();off.loc[change]=p.loc[change]
win=(f>=338)&(f<=370)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(3,2,figsize=(12,8),sharex=True,sharey='row',layout='constrained')
signals=[];picks=[]
for col,side in enumerate(['right','left']):
    def raw(pose):
        _,_,d=br.detect_contacts(pose,side)
        get=lambda key:br.interpolate_column(pose,key)
        return np.stack([d*(get(side+'_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get(side+'_heel_y')-get(side+'_hip_y'),get(side+'_foot_index_y')-get(side+'_hip_y')])
    ref=raw(q)
    for mode,pose in [('vote',q),('off_fixed',off),('off_native',off)]:
        vals=raw(pose);cal=vals if mode=='off_native' else ref
        z=(vals-np.median(cal,axis=1)[:,None])/np.maximum(np.ptp(np.percentile(cal,[25,75],axis=1),axis=0),1e-6)[:,None]
        total=np.array([.62,.25,.13])@z;s=savgol_filter(total,9,2)
        if mode!='off_fixed':assert np.allclose(s,br.detect_contacts(pose,side)[1])
        local=find_peaks(s)[0];di=find_peaks(s,distance=round(.55*p.fps.iat[0]))[0];pk=find_peaks(s,distance=round(.55*p.fps.iat[0]),prominence=.35)[0]
        dt=np.diff(pk)/p.fps.iat[0];valid=pk[:-1][(.45<=dt)&(dt<=1.2)]
        picks.extend((side,mode,f[n],s[n],n in di,n in pk,n in valid) for n in local)
        signals.extend((side,mode,f[n],*vals[:,n],total[n],s[n]) for n in range(len(f)))
        print(side,mode,'local',f[local][win[local]],'distance',f[di][win[di]],'final',f[valid][win[valid]])
        if mode=='off_native':continue
        color='#166b79' if mode=='vote' else '#bb5826'
        for row,curve in enumerate([vals[0],total,s]):
            ax=axes[row,col];ax.plot(f[win],curve[win],'.-',color=color,label='19표' if mode=='vote' else '4프레임 해제')
        ix=valid[win[valid]];axes[2,col].scatter(f[ix],s[ix],facecolors='white',edgecolors=color,s=72 if mode=='vote' else 35,zorder=4)
    axes[0,col].set_title('오른발' if side=='right' else '왼발')
    for ax in axes[:,col]:ax.axvspan(349.5,353.5,alpha=.10,color='purple');ax.set_xticks([338,343,350,353,361,365,370])
for ax,label in zip(axes[:,0],['골반 기준 뒤꿈치 전방 위치\n(영상 너비 단위)','평활 전 총점','9프레임 평활 총점']):ax.set_ylabel(label)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=2);fig.supxlabel('영상 프레임 · 빈 원은 최종 후보');fig.savefig(dest/'comparison.png',dpi=160)
pd.DataFrame(signals,columns='side mode frame forward heel_y toe_y total smooth'.split()).to_csv(dest/'signals.csv',index=False)
df=pd.DataFrame(picks,columns='side mode frame score distance prominence final'.split());df.to_csv(dest/'picks.csv',index=False)
# Final force lookup for each pre-specified event.
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99')
for side,anchor in [('right',350),('left',361)]:
    ts=gt.loc[gt.side==side,'video_clock_s'].to_numpy();vt=p.source_time_s.to_numpy()
    ref=ts[np.argmin(abs(ts-vt[np.searchsorted(f,anchor)]))]
    for mode,g in df[df.side==side].groupby('mode'):
        near=g[g.frame.between(340,366)];print(side,mode,[(r.frame,round(1000*(vt[np.searchsorted(f,r.frame)]-ref),1),r.final) for r in near.itertuples()])
