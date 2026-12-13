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
dest=out/'s10_shoeflow';dest.mkdir(exist_ok=True)
change=(f>=350)&(f<=353)
assert mask[change].all() and change.sum()==4
off=q.copy();off.loc[change]=p.loc[change]
# Manually tracked visible ends of the light-colored sole, in source pixels.
marks=pd.read_csv(dest/'shoe_marks.csv',index_col=0).loc[f[change]].to_numpy().reshape(4,2,2)
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
w,h=cap.get(3),cap.get(4)
hip=off.copy()
flow=pd.read_csv(out/'s10_hip_flow/flow.csv').set_index('frame')
hip.loc[change,'right_hip_y']=flow.loc[f[change],'flow_y'].values/h
shoe=hip.copy()
for j,k in enumerate(['heel','foot_index']):
    shoe.loc[change,['right_'+k+'_x','right_'+k+'_y']]=marks[:,j]/[w,h]
def terms(df):
    get=lambda key:br.interpolate_column(df,key)
    return np.stack([br.detect_contacts(q,'right')[2]*(get('right_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('right_heel_y')-get('right_hip_y'),get('right_foot_index_y')-get('right_hip_y')])
cal=terms(q);med=np.median(cal,axis=1)[:,None];iqr=np.ptp(np.percentile(cal,[25,75],axis=1),axis=0)[:,None]
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
cap.release()
saved=pd.read_csv(dest/'scores.csv')
fig,axes=plt.subplots(2,2,sharey=True,figsize=(10,6.6),layout='constrained')
records=[]
for j,(name,pose,color) in enumerate([('hip',hip,'#425f76'),('shoe',shoe,'#b45221')]):
    raw=np.array([.62,.25,.13])[:,None]*(terms(pose)-med)/iqr
    for row,(label,parts,key) in enumerate([('평활 전',raw,'raw'),('9프레임 평활 후',savgol_filter(raw,9,2),'smooth')]):
        values=saved.loc[saved['mode']==name].set_index('frame').loc[f,key]
        assert np.allclose(values,parts.sum(0))
        for col,start in enumerate([351,352]):
            ix=np.searchsorted(f,start);d=parts[:,ix+1]-parts[:,ix]
            vals=np.r_[d,d.sum()];records.append([name,key,start,*vals])
            ax=axes[row,col];bars=ax.bar(np.arange(4)+(j-.5)*.38,vals,.37,color=color,label=['엉덩이만','엉덩이+신발'][j]);ax.axhline(0,color='#555',lw=.7)
            ax.set(xticks=np.arange(4),xticklabels=['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','총점'],title=f'{label} · F{start} → F{start+1}')
axes[0,0].set_ylabel('가중 점수 변화');axes[1,0].set_ylabel('가중 점수 변화')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
fig.savefig(dest/'interval_contributions.png',dpi=165)
r=pd.DataFrame(records,columns=['mode','stage','start','forward','heel_y','toe_y','sum']);r.to_csv(dest/'interval_contributions.csv',index=False);print(r.round(4).to_string(index=False))
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="right"').video_clock_s.to_numpy()
times=p.source_time_s.to_numpy()[np.searchsorted(f,[351,352,353])];ref=gt[np.argmin(abs(gt-times[0]))];print('force ms',((times-ref)*1000).round(1))
