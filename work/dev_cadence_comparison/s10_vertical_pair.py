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
def components(p):
    peaks,score,d=br.detect_contacts(p,'left')
    get=lambda k:br.interpolate_column(p,k)
    raws=[d*(get('left_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('left_heel_y')-get('left_hip_y'),get('left_foot_index_y')-get('left_hip_y')]
    z=np.array([br.robust_z(a)*w for a,w in zip(raws,[.62,.25,.13])])
    parts=savgol_filter(z,9,2)
    assert np.allclose(score,parts.sum(axis=0))
    return peaks,np.vstack([parts,score]),np.array(raws)
pk0,b,r0=components(p);pk1,c,r1=components(q)
dest=out/'s10_vertical_pair';dest.mkdir(exist_ok=True)
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
wh=np.array([cap.get(3),cap.get(4)])
ids=np.searchsorted(f,[350,351,362]);targets=np.searchsorted(f,[350,361])
base_y=p.left_heel_y.to_numpy()*wh[1];after_y=q.left_heel_y.to_numpy()*wh[1];hip=p.left_hip_y.to_numpy()*wh[1]
assert np.allclose(p.left_hip_y,q.left_hip_y,equal_nan=True)
iqr=np.ptp(np.percentile(r1[1],[25,75]))
swap_effect=savgol_filter(.25*(r1[1]-r0[1])/iqr,9,2)
norm_effect=c[1]-b[1]-swap_effect
for n in ids:
    pulse=np.zeros(len(f));pulse[n]=.25*(r1[1,n]-r0[1,n])/iqr
    print('F',f[n], 'hip heel0 heel1',np.round([hip[n],base_y[n],after_y[n]],2),'dY',round(after_y[n]-base_y[n],2),'contribution',savgol_filter(pulse,9,2)[targets])
forward=c[0]+b[1]+b[2];both=c[0]+c[1]+b[2]
for n in targets:
    print('peak',f[n], 'vert0 vert1 geom norm total0 total1',np.round([b[1,n],c[1,n],swap_effect[n],norm_effect[n],forward[n],both[n]],5))
from scipy.signal import find_peaks
for name,s in [('forward',forward),('both',both)]:
    pk=find_peaks(s,distance=round(.55*p.fps.iat[0]),prominence=.35)[0]
    print(name,'peaks',f[pk][(f[pk]>=345)&(f[pk]<=365)])
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(3,2,figsize=(11,8),sharey='row',layout='constrained')
clips=[]
for col,n in enumerate(targets):
    ix=np.arange(n-5,n+6)
    for row,lines in enumerate([[(hip,'엉덩이 · 공통'),(base_y,'기존 뒤꿈치'),(after_y,'교환 후 뒤꿈치')],[(b[1],'기존 수직 점수'),(c[1],'교환 후 수직 점수')],[(forward,'전방만 보정'),(both,'전방+수직 보정')]]):
        ax=axs[row,col]
        for (s,label),color in zip(lines,(['#666','#147982','#af4b20'] if row==0 else ['#147982','#af4b20'])):
            ax.plot(f[ix],s[ix],'.-',label=label,color=color)
        ax.axvline(f[n],ls=':',color='gray');ax.legend(fontsize=8);ax.set_ylabel(['영상 y (px)','가중 수직 점수','후보 총점'][row])
    axs[0,col].set_title(f'F{f[n]} 부근')
    if col==0:axs[0,col].invert_yaxis()
    points=np.stack([p.iloc[ix][[f'{s}_{j}_{a}' for j in ('hip','knee','ankle','heel','foot_index') for a in 'xy']].to_numpy().reshape(-1,5,2)*wh for s in ('left','right')],axis=1)
    lo=np.maximum(0,np.nanmin(points,axis=(0,1,2))-25).astype(int);hi=np.minimum(wh,np.nanmax(points,axis=(0,1,2))+25).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[ix[0]]-1));frames=[]
    for h,k in enumerate(ix):
        ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==f[k]
        canvas=Image.new('RGB',(576,303),'#152532');d=ImageDraw.Draw(canvas)
        d.text((4,4),f'peak F{f[n]} | F{f[k]} | swap={int(mask[k])} | L orange / R cyan',fill='white')
        for j,title in enumerate(['Original','Base','19-vote']):
            view=img.copy()
            if j:
                for leg,color in enumerate([(20,163,255),(225,205,0)]):
                    xy=points[h,leg].copy()
                    if j==2 and mask[k]:xy[1:]=points[h,1-leg,1:]
                    if np.isfinite(xy).all():
                        xy=xy.round().astype(int);cv2.polylines(view,[xy],False,color,2);cv2.circle(view,tuple(xy[3]),6,color,2)
            crop=Image.fromarray(cv2.cvtColor(view[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_BGR2RGB));crop.thumbnail((190,256));canvas.paste(crop,(192*j,42));d.text((192*j+4,24),title,fill='white')
        frames.append(canvas)
    clips.append(frames)
cap.release()
fig.savefig(dest/'vertical.png',dpi=150)
merged=[]
for a,z in zip(*clips):
    tile=Image.new('RGB',(1152,303));tile.paste(a);tile.paste(z,(576,0));merged.append(tile)
merged[0].save(dest/'compare.gif',save_all=True,append_images=merged[1:],duration=380,loop=0)
merged[6].save(dest/'next.png')
# Score after visual and signal measurements are complete.
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="left"').video_clock_s.to_numpy()
for n in targets:
    print('nearest force ms',f[n],(p.source_time_s.iat[n]-gt[np.argmin(abs(gt-p.source_time_s.iat[n]))])*1000)
