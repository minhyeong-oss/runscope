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
dest=out/'s10_right_terms';dest.mkdir(exist_ok=True)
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
frames=[343,350,351,353,365]
window=(f>=340)&(f<=368)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,sharey=True,figsize=(12,4),layout='constrained')
rows=[]
for ax,terms,title in zip(axes,[a,b],['기존','19표 보정']):
    parts=np.vstack([terms,terms.sum(axis=0)])
    for curve,name,color in zip(parts,['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','총점'],['#087a82','#b05023','#8564ac','#222222']):
        ax.plot(f[window],curve[window],'.-',color=color,label=name,lw=2 if name=='총점' else 1.4)
    ax.axvspan(349.75,351.25,alpha=.13,color='#518d68')
    ax.set(xticks=frames,title=title,xlabel='영상 프레임',ylabel='가중 점수');ax.tick_params(axis='x',labelrotation=45)
    for n in [343,349,350,351,352,353,365]:
        i=np.searchsorted(f,n);rows.append([title,n,*parts[:,i],*(parts[:,i]-parts[:,i-1])])
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=4);fig.savefig(dest/'components.png',dpi=165)
df=pd.DataFrame(rows,columns=['mode','frame','forward','heel_y','toe_y','total','d_forward','d_heel','d_toe','d_total']);df.to_csv(dest/'components.csv',index=False);print(df.round(3).to_string(index=False))
clip=Image.open(out/'s10_right_gate/tracking.gif')
sheet=Image.new('RGB',(clip.width,clip.height*len(frames)))
for i,n in enumerate(frames):
    clip.seek(n-338);sheet.paste(clip.convert('RGB'),(0,i*clip.height))
sheet.thumbnail((660,1100));sheet.save(dest/'poses.jpg')
# Final force comparison on the same reference contact.
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="right"').video_clock_s.to_numpy()
vt=p.source_time_s.to_numpy();g=gt[np.argmin(abs(gt-vt[np.searchsorted(f,350)]))]
print('force',g,((vt[np.searchsorted(f,frames)]-g)*1000).round(1))
