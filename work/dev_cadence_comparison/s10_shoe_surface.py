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
marks=np.array([[[1074,761],[892,811]],[[1021,792],[832,803]],[[959,815],[795,786]],[[930,827],[781,776]]])
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
w,h=cap.get(3),cap.get(4)
hip=off.copy()
flow=pd.read_csv(out/'s10_hip_flow/flow.csv').set_index('frame')
hip.loc[change,'right_hip_y']=flow.loc[f[change],'flow_y'].values/h
shoe=hip.copy()
for j,k in enumerate(['heel','foot_index']):
    shoe.loc[change,['right_'+k+'_x','right_'+k+'_y']]=marks[:,j]/[w,h]
pd.DataFrame(marks.reshape(4,4),index=f[change],columns=['heel_x','heel_y','toe_x','toe_y']).to_csv(dest/'shoe_marks.csv')
def terms(df):
    get=lambda key:br.interpolate_column(df,key)
    return np.stack([br.detect_contacts(q,'right')[2]*(get('right_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('right_heel_y')-get('right_hip_y'),get('right_foot_index_y')-get('right_hip_y')])
cal=terms(q);med=np.median(cal,axis=1)[:,None];iqr=np.ptp(np.percentile(cal,[25,75],axis=1),axis=0)[:,None]
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(2,1,figsize=(9,6),layout='constrained'); rows=[]; candidates=[]
for name,pose,color in [('hip',hip,'#485e71'),('shoe',shoe,'#ae4e23')]:
    total=np.array([.62,.25,.13])@((terms(pose)-med)/iqr);s=savgol_filter(total,9,2)
    rawpk=find_peaks(total)[0];loc=find_peaks(s)[0];pk=find_peaks(s,distance=round(.55*p.fps.iat[0]),prominence=.35)[0];dt=np.diff(pk)/p.fps.iat[0];valid=pk[:-1][(.45<=dt)&(dt<=1.2)]
    if name=='hip':
        saved=pd.read_csv(out/'s10_hip_flow/scores.csv').query("mode=='main'")
        assert np.allclose(saved.total,total) and np.allclose(saved.smooth,s)
    for label,ids in [('raw',rawpk),('smooth',loc),('final',valid)]:
        candidates.extend((name,label,n) for n in f[ids])
        print(name,label,f[ids][(f[ids]>=341)&(f[ids]<=366)])
    rows.extend(zip([name]*len(f),f,total,s))
    view=(f>=341)&(f<=366)
    for ax,signal,title,pks in zip(axs,[total,s],['평활 전 총점','9프레임 평활 후 총점'],[rawpk,valid]):
        ax.plot(f[view],signal[view],'.-',color=color,label='엉덩이만' if name=='hip' else '엉덩이 + 신발')
        ix=pks[view[pks]];ax.scatter(f[ix],signal[ix],facecolor='none',edgecolor=color,s=70)
        ax.set_title(title)
for ax in axs:ax.axvspan(349.5,353.5,color='gray',alpha=.12);ax.legend()
fig.supxlabel('위의 원은 국소 피크, 아래의 원은 최종 후보');fig.savefig(dest/'scores.png',dpi=150)
df=pd.DataFrame(rows,columns=['mode','frame','raw','smooth']);df.to_csv(dest/'scores.csv',index=False);print(df.query('350<=frame<=354').round(4).to_string(index=False))
pd.DataFrame(candidates,columns=['mode','stage','frame']).to_csv(dest/'candidates.csv',index=False)
cap.set(cv2.CAP_PROP_POS_FRAMES,347);seq=[]
for fr in range(348,356):
    ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==fr
    n=np.searchsorted(f,fr);tile=Image.new('RGB',(960,350),'#152535');d=ImageDraw.Draw(tile)
    d.text((4,4),f'F{fr}   R leg cyan | heel yellow | toe pink',fill='white')
    for c,(title,pose) in enumerate([('Original',None),('Hip only',hip),('Hip + shoe',shoe)]):
        bgr=img.copy()
        if pose is not None:
            xy=np.rint(pose.iloc[n][['right_'+j+'_'+k for j in ['hip','knee','ankle','heel','foot_index'] for k in 'xy']].to_numpy(dtype=float).reshape(-1,2)*[w,h]).astype(int)
            cv2.polylines(bgr,[xy],False,(224,209,0),2)
            for pt,co in zip(xy[-2:],[(0,255,255),(190,30,255)]):cv2.circle(bgr,tuple(pt),6,co,2)
        im=Image.fromarray(cv2.cvtColor(bgr[335:880,700:1240],cv2.COLOR_BGR2RGB));im.thumbnail((317,305))
        tile.paste(im,(320*c,41));d.text((320*c+5,23),title,fill='white')
    seq.append(tile)
cap.release();seq[0].save(dest/'compare.gif',save_all=True,append_images=seq[1:],duration=450,loop=0)
# Force labels read only after saving the annotations, predictions and displays.
gt=pd.read_csv(out/'multi_open_event_scores.csv').query("subject=='Subj10' and run==99 and side=='right'").video_clock_s.to_numpy()
tt=p.source_time_s.to_numpy();ref=gt[np.argmin(abs(gt-tt[np.searchsorted(f,351)]))]
print('errors',[(i,round(1000*(tt[np.searchsorted(f,i)]-ref),1)) for i in (343,350,351,352,353,354,365)])
