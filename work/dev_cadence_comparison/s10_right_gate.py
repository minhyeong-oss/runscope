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
from scipy.signal import peak_prominences
dest=out/'s10_right_gate';dest.mkdir(exist_ok=True)
side='right'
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
win=(f>=338)&(f<=369);rows=[]
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(2,2,figsize=(12,6.5),sharex=True,layout='constrained')
for ax,key,title in zip(axes.flat,['000','100','110','111'],['기존','전방만 보정','전방+수직 보정','19표 전체 보정']):
    parts=np.stack([(b if bit=='1' else a)[i] for i,bit in enumerate(key)])
    s=parts.sum(0);dist=round(.55*p.fps.iat[0])
    allpk=find_peaks(s)[0];sp=find_peaks(s,distance=dist)[0];passed=find_peaks(s,distance=dist,prominence=.35)[0]
    dt=np.diff(passed)/p.fps.iat[0];valid=passed[:-1][(.45<=dt)&(dt<=1.2)]
    for i in allpk[win[allpk]]:
        rows.append((key,f[i],s[i],peak_prominences(s,[i])[0][0],i in sp,i in passed,i in valid))
    print(key,'F349-352',s[np.searchsorted(f,[349,350,351,352])].round(3))
    for sig,name,color in zip([*parts,s],['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','총점'],['#147b89','#af552b','#766ba6','#262626']):
        ax.plot(f[win],sig[win],'.-',lw=1,label=name,color=color)
    for pk,mark,color,label in [(allpk,'o','#bd6824','국소 피크'),(valid,'s','#00644f','최종 후보')]:
        ix=pk[win[pk]];ax.scatter(f[ix],s[ix],marker=mark,s=65,edgecolors=color,facecolors='none',label=label)
    ax.axvline(350,ls=':',color='gray');ax.set_title(title);ax.set_xticks([338,343,350,355,360,365,369])
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=6);fig.supxlabel('영상 프레임');fig.savefig(dest/'peaks.png',dpi=150)
audit=pd.DataFrame(rows,columns=['mode','frame','score','prom','distance','prom_gate','final']);audit.to_csv(dest/'audit.csv',index=False);print(audit.round(3).to_string(index=False))
# Side-specific pose overlays across the entire competition window
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'));wh=np.array([cap.get(3),cap.get(4)])
def xy(pose):
    return np.stack([pose.loc[win,[f'{leg}_{joint}_{axis}' for joint in ['knee','ankle','heel','foot_index'] for axis in 'xy']].to_numpy().reshape(-1,4,2)*wh for leg in ['left','right']],axis=1)
pts=[xy(p),xy(q)];lo=np.maximum(0,np.nanmin(pts[0],axis=(0,1,2))-25).astype(int);hi=np.minimum(wh,np.nanmax(pts[0],axis=(0,1,2))+25).astype(int)
cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[win][0]-1));frames=[]
for h,n in enumerate(f[win]):
    ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==n
    tile=Image.new('RGB',(810,260),'#122536');d=ImageDraw.Draw(tile);d.text((4,3),f'F{n}   left: orange | right: cyan   swap={int(mask[np.searchsorted(f,n)])}',fill='white')
    for col,name in enumerate(['Original','Base','19-vote']):
        view=img.copy()
        if col:
            for leg,color in enumerate([(23,154,255),(230,205,0)]):
                coords=pts[col-1][h,leg]
                if np.isfinite(coords).all():
                    coords=coords.round().astype(int);cv2.polylines(view,[coords],False,color,2);cv2.circle(view,tuple(coords[2]),5,color,2)
        im=Image.fromarray(cv2.cvtColor(view[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_BGR2RGB));im.thumbnail((268,214));tile.paste(im,(270*col,42));d.text((270*col+4,23),name,fill='white')
    frames.append(tile)
cap.release();frames[0].save(dest/'tracking.gif',save_all=True,append_images=frames[1:],duration=240,loop=0)
# Only now score relative to the single right-foot force contact under investigation.
times=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="right"').video_clock_s.to_numpy()
ref=times[np.argmin(abs(times-p.source_time_s.iat[np.searchsorted(f,350)]))]
print('ref',ref,'ms',{n:round(1000*(p.source_time_s.iat[np.searchsorted(f,n)]-ref),1) for n in sorted(set(audit.frame)|{350,351})})
