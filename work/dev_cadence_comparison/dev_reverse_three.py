from pathlib import Path
from itertools import combinations
import cv2, numpy as np,pandas as pd
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
root=out.parents[1]
s=pd.read_csv(out/'dev_one_frame_motion_prescore.csv').query('censored==0').dropna(subset=['motion'])
pairs=[]
for _,g in s.groupby(['subject','run','side']):
    for a,b in combinations(g.index,2):
        if s.at[a,'motion']>s.at[b,'motion']: a,b=b,a
        if s.at[a,'motion']<s.at[b,'motion'] and s.at[a,'onset']>s.at[b,'onset']:pairs.append((a,b))
assert len(pairs)==62
idx=np.load(root/'experiments/temporal_tcn_v1/artifacts/development_sequences_64.npz')['source_rows']
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
probs=np.load(root/'experiments/hybrid_v1/artifacts/development_oof_component_probabilities.npz')['tcn']
data={}
off=np.arange(-3,4)
for (sub,run,side),g in s.loc[sorted(set(sum((list(x) for x in pairs),[])))].groupby(['subject','run','side']):
    assert sub in ['Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12']
    p=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv').set_index('source_frame_index')
    cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_{run}_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)])
    for k,v in g.iterrows():
        n=round(v.early*33); fs=n+off
        pts=np.stack([p.loc[fs,[f'{leg}_{j}_{axis}' for j in ['hip','knee','ankle','heel','foot_index'] for axis in 'xy']].to_numpy().reshape(-1,5,2)*wh for leg in [side,'right' if side=='left' else 'left']])
        flat=pts.reshape(-1,2)
        lo=np.maximum(0,np.nanmin(flat,axis=0)-25).astype(int)
        hi=np.minimum(wh,np.nanmax(flat,axis=0)+25).astype(int)
        tiles=[]
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(fs[0]))
        for i,f in enumerate(fs):
            ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==f+1
            raw=img.copy()
            for leg,color in [(1,(30,155,220)),(0,(250,240,15))]:
                for u,w in [(0,1),(1,2),(2,3),(3,4),(2,4)]:
                    seg=pts[leg,i,[u,w]]
                    if np.isfinite(seg).all(): cv2.line(img,*np.rint(seg).astype(int),color,2,cv2.LINE_AA)
            crop=np.hstack([m[lo[1]:hi[1],lo[0]:hi[0]] for m in [raw,img]])
            im=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));im.thumbnail((445,182));tiles.append(im)
        r=d[(d.subject==sub)&(d.run==run)&(d.side==side)&(np.rint(d.start*33)==n+1)].iloc[0]
        grid=np.linspace(max(p.source_time_s.iloc[0],r.start-.12),min(p.source_time_s.iloc[-1],r.start+r.duration),64)
        data[k]=(tiles,pts[0,:,3:5],(grid-v.early)*1000,probs[r.name,:,0])
    cap.release()
# Only now join the saved force scores.
keys=['subject','run','side','i','j']
score=s.reset_index().merge(pd.read_csv(out/'dev_advance_bias_scored.csv',usecols=keys+['old_ms','new_ms']),on=keys,validate='one_to_one').set_index('index')
delta=score.new_ms.abs()-score.old_ms.abs()
reverse=[(a,b) for a,b in pairs if delta[a]<0<delta[b]]
assert len(reverse)==3 and sum(delta[a]>0>delta[b] for a,b in pairs)==19
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(3,6,figsize=(17,7),sharex=True,sharey='row',layout='constrained')
images=[Image.new('RGB',(910,633),'#182535') for _ in off]
for row,pair in enumerate(reverse):
    for col,k in enumerate(pair):
        v=s.loc[k];tiles,pts,x,y=data[k];n=round(v.early*33)+1
        print(row+1,v.subject,v.run,v.side,n+1,n,round(v.motion,3),round(v.onset,1),np.round(np.interp([0,1000/33],x,y),3),np.round(pts[4]-pts[3],1).tolist(),score.loc[k,['old_ms','new_ms']].to_list())
        panel=axs[:,2*row+col]
        for coord,ax in enumerate(panel[:2]):
            ax.plot(off*1000/33,(pts-pts[3])[:,:,coord],'.-')
        panel[2].plot(x,y,'.-',ms=2,color='#853684')
        panel[2].scatter(v.onset,np.interp(v.onset,x,y),c='black',marker='v',s=24)
        for ax in panel:
            ax.axvspan(0,1000/33,color='#c6d9e8',alpha=.38);ax.set_xlim(-93,94)
        panel[0].set_title(f'쌍 {row+1} · F{n+1}→{n}')
        for i,im in enumerate(tiles):
            x0=455*col;y0=211*row
            images[i].paste(im,(x0+(455-im.width)//2,y0+23))
            ImageDraw.Draw(images[i]).text((x0+6,y0+5),f'Pair {row+1} | {v.subject} run{v.run} {v.side} | F{n+off[i]} '+('EARLY' if off[i]==0 else 'OLD' if off[i]==1 else ''),fill='white')
axs[0,0].legend(['뒤꿈치','발끝'],fontsize=8)
for ax,l in zip(axs[:,0],['수평 변위 (px)','수직 변위 (px, 아래 +)','TCN 착지 확률']):ax.set_ylabel(l)
fig.supxlabel('전방 후보 기준 시간 (ms) · 음영 양끝은 전방 후보와 기존 후보 · ▼ 상승 시작')
fig.savefig(out/'dev_reverse_three.png',dpi=145)
images[0].save(out/'dev_reverse_three.gif',save_all=True,append_images=images[1:],duration=400,loop=0)
images[4].save(out/'dev_reverse_three_still.jpg')
