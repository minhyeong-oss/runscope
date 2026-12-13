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
dst=out/'s10_shoe_x_split';dst.mkdir(exist_ok=True)
frames=np.arange(351,354);idx=np.searchsorted(f,frames)
xheel=shoe.right_heel_x.to_numpy()[idx]*w
xhip=(shoe.right_hip_x+shoe.left_hip_x).to_numpy()[idx]*w/2
yhip=(shoe.right_hip_y+shoe.left_hip_y).to_numpy()[idx]*h/2
direction=br.detect_contacts(q,'right')[2];assert direction==-1
heel=direction*np.diff(xheel);pelvis=direction*np.diff(xhip);net=heel-pelvis
scale=.62/(iqr[0,0]*w)
df=pd.DataFrame(dict(start=frames[:-1],heel_px=heel,pelvis_px=pelvis,relative_px=net,heel_score=heel*scale,pelvis_score=-pelvis*scale,score=net*scale))
r=pd.read_csv(dest/'interval_contributions.csv').query("mode=='shoe' and stage=='raw'").sort_values('start')
assert np.allclose(df.score,r.forward);df.to_csv(dst/'deltas.csv',index=False)
print('x',xheel,xhip);print(df.round(5).to_string(index=False))
fig,(a,b)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ar,l in [(xheel,'신발 뒤축'),(xhip,'골반 중점')]:a.plot(frames,direction*(ar-ar[0]),'.-',ms=9,label=l)
a.set(xticks=frames,xlabel='영상 프레임',ylabel='F351 대비 이동 (px)',title='진행 방향은 화면 왼쪽 (+)');a.legend()
for i,(ar,l) in enumerate([(heel,'뒤축 이동'),(-pelvis,'골반 이동의 기여'),(net,'합계')]):
    bars=b.bar(np.arange(2)+(i-1)*.24,ar,width=.23,label=l);b.bar_label(bars,fmt='%.1f',fontsize=8)
b.set(xticks=np.arange(2),xticklabels=['F351 → F352','F352 → F353'],ylabel='골반 기준 뒤축 이동에 기여한 값 (px)');b.legend(fontsize=8);b.set_ylim(-10,100);b.axhline(0,c='gray',lw=.6)
fig.savefig(dst/'split.png',dpi=160)
cap.set(cv2.CAP_PROP_POS_FRAMES,350);seq=[]
for i,n in enumerate(frames):
    ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==n
    tile=Image.new('RGB',(660,350),'#172630');d=ImageDraw.Draw(tile);d.text((6,4),f'F{n} | Original / marked | heel: yellow | pelvis midpoint: cyan',fill='white')
    for k in range(2):
        view=img.copy()
        if k:
            for xx,yy,col in [(xheel[i],marks[i+1,0,1],(0,230,255)),(xhip[i],yhip[i],(235,214,0))]:
                pt=(round(xx),round(yy));cv2.circle(view,pt,7,col,2);cv2.line(view,(pt[0],300),(pt[0],860),col,1)
        im=Image.fromarray(cv2.cvtColor(view[300:865,700:1260],cv2.COLOR_BGR2RGB));im.thumbnail((328,325));tile.paste(im,(330*k,23))
    seq.append(tile)
cap.release();seq[0].save(dst/'raw.gif',save_all=True,append_images=seq[1:],duration=650,loop=0)
gt=pd.read_csv(out/'multi_open_event_scores.csv').query("subject=='Subj10' and run==99 and side=='right'").video_clock_s.to_numpy();tt=p.source_time_s.to_numpy()[idx];ref=gt[np.argmin(abs(gt-tt[0]))];print('force ms',((tt-ref)*1000).round(1))
