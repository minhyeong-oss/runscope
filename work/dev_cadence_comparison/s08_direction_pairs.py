from pathlib import Path
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent;root=out.parents[1]
pre=pd.read_csv(out/'late_signals_before_score.csv').query("subject=='Subj08' and side=='right' and frames==1").copy()
poses={};records=[]
for run,g in pre.groupby('run'):
 p=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/Subj08_run{run}_side_10s_to_22s_mediapipe.csv')
 poses[run]=p;head=(p.nose_x-(p.left_hip_x+p.right_hip_x)/2).median();sgn=np.sign(head);assert sgn!=0
 for r in g.itertuples():
    dx=(p.right_heel_x.iloc[r.i]-p.right_heel_x.iloc[r.j])*100;assert np.isclose(dx,r.heel_x)
    records.append(dict(run=run,i=r.i,j=r.j,oldF=int(p.source_frame_index.iloc[r.i])+1,earlyF=int(p.source_frame_index.iloc[r.j])+1,sign=sgn,motion=dx*sgn))
d=pd.DataFrame(records);d.to_csv(out/'s08_direction_prescore.csv',index=False)
# Only now link previously frozen force scores. Rank same-trial discordant pairs by absolute motion difference.
ref=pd.read_csv(out/'dev_advance_bias_scored.csv').query("subject=='Subj08' and side=='right'")
a=d.merge(ref[['run','i','j','old_ms','new_ms','delta']],on=['run','i','j'],validate='one_to_one').query('old_ms>0').copy()
a['group']=np.where(a.delta<0,'가까워짐','멀어짐')
assert a.group.value_counts().to_dict()=={'가까워짐':12,'멀어짐':12}
a.to_csv(out/'s08_direction_scored.csv',index=False)
print(a.groupby(['run','group']).motion.agg(['count','median','min','max']).round(3))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,a.run.nunique(),figsize=(14,5.8),sharex=True,layout='constrained',squeeze=False)
ranked=[]
for ax,(run,g) in zip(axs.flat,a.groupby('run')):
 g=g.sort_values('oldF').reset_index(drop=True)
 ax.barh(g.index,g.motion,color=['#147e70' if v<0 else '#ba5c3c' for v in g.delta]);ax.axvline(0,color='gray',ls=':')
 ax.set_yticks(g.index,[f'F{r.oldF}→{r.earlyF} · {r.group}' for r in g.itertuples()],fontsize=8);ax.invert_yaxis()
 ax.set(title=f'run{run} · {len(g)}건',xlabel='진행 방향 변위 (화면 너비 %)')
 for u in g[g.delta<0].itertuples():
    for v in g[g.delta>0].itertuples():ranked.append((abs(u.motion-v.motion),run,u,v))
fig.suptitle('08번 오른발 · 전방 후보에서 기존 후보까지의 뒤꿈치 이동\n음수 = 주행 반대 방향   |   초록 = 앞당겨 가까워짐, 주황 = 멀어짐')
fig.savefig(out/'s08_direction.png',dpi=150)
gap,run,u,v=min(ranked,key=lambda z:z[0]);print('closest',gap,run,[(r.oldF,r.earlyF,r.motion,r.old_ms,r.new_ms) for r in (u,v)],'signs',d.groupby('run').sign.first().to_dict())
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16)
p=poses[run];cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/Subj08/run_{run}_side_anonymized.avi'))
scale=np.array([cap.get(3),cap.get(4)]);panels={}
for col,r in enumerate((u,v)):
 q=p.iloc[r.i-4:r.i+5];pts=np.stack([q[[f'{foot}_{joint}_{axis}' for joint in ['hip','knee','ankle','heel','foot_index'] for axis in 'xy']].to_numpy().reshape(-1,5,2)*scale for foot in ['right','left']])
 box=pts.reshape(-1,2);lo=np.maximum(0,np.floor(np.nanmin(box,0)-20)).astype(int);hi=np.minimum(scale,np.ceil(np.nanmax(box,0)+20)).astype(int)
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(q.iloc[0].source_frame_index))
 for k,fr in enumerate(q.source_frame_index):
    ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==fr
    raw=b.copy()
    for l,color in [(1,(42,161,232)),(0,(230,230,8))]:
        xy=pts[l,k]
        for j,m in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
            if np.isfinite(xy[[j,m]]).all():cv2.line(b,tuple(xy[j].round().astype(int)),tuple(xy[m].round().astype(int)),color,2,cv2.LINE_AA)
    im=Image.fromarray(cv2.cvtColor(np.hstack([z[lo[1]:hi[1],lo[0]:hi[0]] for z in [raw,b]]),cv2.COLOR_BGR2RGB));im.thumbnail((512,265))
    panels[col,k]=im
cap.release();frames=[]
for k in range(9):
 sheet=Image.new('RGB',(1040,307),'#192634')
 for col,r in enumerate([u,v]):
    im=panels[col,k];x=col*520;sheet.paste(im,(x+(520-im.width)//2,38))
    ImageDraw.Draw(sheet).text((x+6,9),f'run{run}  F{r.oldF+k-4}  |  '+('closer' if col==0 else 'farther')+'  '+({3:'HEEL-ONLY',4:'ORIGINAL'}.get(k,''),)[0],font=font,fill='white')
 frames.append(sheet)
frames[0].save(out/'s08_direction_pair.gif',save_all=True,append_images=frames[1:],duration=300,loop=0)
img=Image.new('RGB',(1040,614));img.paste(frames[3]);img.paste(frames[4],(0,307));img.save(out/'s08_direction_pair.jpg',quality=93)
