from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent;root=out.parents[1]
p=pd.read_csv(root/'experiments/boundary_regression_v1/artifacts/raw_pose/Subj05_run99_side_10s_to_22s_mediapipe.csv').set_index('source_frame_index')
p.index+=1
s=pd.read_csv(out/'advance05_06_signals.csv').query("subject=='Subj05' and run==99 and side=='right'").set_index('frame')
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj05/run_99_side_anonymized.avi'))
scale=np.array([cap.get(3),cap.get(4)])
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
visual=pd.read_csv(out/'s05_shoe_review_visual.csv').merge(pd.read_csv(out/'s05_shoe_review_key.csv'),on='code',validate='one_to_one')
frames=sorted(visual.loc[(visual['exit']==0)&(visual.old-visual.early==1),'old'],key=lambda n:(n!=427,n))
assert len(frames)==6
fig,axs=plt.subplots(3,6,figsize=(18,7),sharex=True,sharey='row',layout='constrained')
off=np.arange(-4,5);tiles={};metrics=[]
exp=root/'experiments'
idx=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')['source_rows']
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
probs=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')['tcn']
saved=pd.read_csv(out/'s05_run99_rise_prescore.csv')
for col,n in enumerate(frames):
 f=n+off; assert s.loc[n,'base'] and s.loc[n-1,'heel']
 q=p.loc[f]
 pts=np.stack([q[[f'{leg}_{joint}_{k}' for joint in ['hip','knee','ankle','heel','foot_index'] for k in 'xy']].to_numpy().reshape(len(f),5,2)*scale for leg in ['right','left']])
 assert np.isfinite(pts).all()
 box=pts.reshape(-1,2);lo=np.maximum(0,np.floor(box.min(0)-20)).astype(int);hi=np.minimum(scale,np.ceil(box.max(0)+20)).astype(int)
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[0]-1))
 for j,fr in enumerate(f):
    ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==fr
    raw=b.copy()
    for leg,color in [(1,(45,150,220)),(0,(240,238,8))]:
        xy=pts[leg,j].round().astype(int)
        for u,v in [(0,1),(1,2),(2,3),(3,4),(4,2)]:cv2.line(b,tuple(xy[u]),tuple(xy[v]),color,2,cv2.LINE_AA)
    im=Image.fromarray(cv2.cvtColor(np.hstack([im[lo[1]:hi[1],lo[0]:hi[0]] for im in [raw,b]]),cv2.COLOR_BGR2RGB))
    im.thumbnail((540,300));tiles[n,j]=im
 for k in [0,1]:
    ax=axs[k,col]
    for u,color,label in [(3,'#1979a1','뒤꿈치'),(4,'#d28435','발끝')]:
        v=pts[0,:,u,k];ax.plot(off,v-v[4],'.-',color=color,label=label)
    ax.set_ylabel(['수평 변위 (px, 오른쪽 +)','수직 변위 (px, 아래 +)'][k])
 ax=axs[2,col];v=s.loc[f]
 h=saved[np.rint(saved.old*33)+1==n].iloc[0]
 matches=d[(d.subject=='Subj05')&(d.run==99)&(d.side=='right')&(np.rint(d.start*33)==n-1)]
 assert len(matches)==1
 r=matches.iloc[0]
 g=np.linspace(max(p.source_time_s.iloc[0],r.start-.12),min(p.source_time_s.iloc[-1],r.start+r.duration),64)
 y=probs[r.name,:,0]
 ax.plot((g-h.old)*33,y,'o-',ms=2,c='#754590',label='TCN 착지 확률')
 onset=h.early+h.onset_ms/1000
 ax.scatter((onset-h.old)*33,np.interp(onset,g,y),marker='v',color='black',label='상승 시작',zorder=4)
 ax.set(xlim=(-4,4),ylim=(-.03,1.04),ylabel='TCN 착지 확률',xlabel='기존 후보 기준 프레임')
 print(n,h.p_early,h.p_old,h.onset_ms)
 for ax in axs[:,col]:
    ax.axvline(-1,color='#247961',ls='--',lw=1);ax.axvline(0,color='#626377',ls=':',lw=1)
 axs[0,col].set_title(f'전방 F{n-1} · 기존 F{n}')
 metrics.append([n,*(pts[0,4,3:5]-pts[0,3,3:5]).ravel(),s.loc[n-1,'forward']-s.loc[n,'forward'],(v.heel_y+v.toe_y).loc[n-1]-(v.heel_y+v.toe_y).loc[n]])
cap.release()
axs[0,0].legend();axs[2,0].legend(ncol=3,fontsize=8)
fig.savefig(out/'s05_f427_controls_curves.png',dpi=145)
images=[];font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
for j,o in enumerate(off):
 sheet=Image.new('RGB',(1440,580),'#162431');pen=ImageDraw.Draw(sheet)
 for col,n in enumerate(frames):
    im=tiles[n,j].copy();im.thumbnail((475,249));x=480*(col%3);top=290*(col//3)
    sheet.paste(im,(x+(480-im.width)//2,top+39));pen.text((x+12,top+10),f'[{n}] F{n+o}    |    '+('HEEL-ONLY' if o==-1 else 'ORIGINAL' if o==0 else f'{o:+d} frames'),fill='white',font=font)
 images.append(sheet)
images[0].save(out/'s05_f427_controls.gif',save_all=True,append_images=images[1:],duration=300,loop=0)
a=pd.DataFrame(metrics,columns=['oldF','heel_dx','heel_dy','toe_dx','toe_dy','diff_forward','diff_vertical'])
a.to_csv(out/'s05_f427_controls_prescore.csv',index=False);print(a.round(3).to_string(index=False))
