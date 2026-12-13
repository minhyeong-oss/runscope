from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/hybrid_v1/src'))
import evaluate_hybrid as h
idx=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
bundle=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
p=pd.read_csv(h.BOUNDARY_DIR/'artifacts/raw_pose/Subj06_run81_side_10s_to_22s_mediapipe.csv')
t=p.source_time_s.to_numpy()
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name();plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
rows=[]
for old,color in [(639,'#176d77'),(511,'#ad6131')]:
 i=np.flatnonzero(p.source_frame_index==old-1).item();j=i-1
 r=d[(d.subject=='Subj06')&(d.run==81)&(d.side=='right')&np.isclose(d.start,t[i],rtol=0,atol=1e-8)].iloc[0]
 assert bundle['subjects'][r.name]=='Subj06'
 grid=np.linspace(max(t[0],r.start-.12),min(t[-1],r.start+r.duration),64)
 prob=bundle['tcn'][r.name,:,0];win=np.flatnonzero(abs(grid-r.H)<=.15)
 pk=win[prob[win].argmax()];pre=win[win<=pk];lo=pre[prob[pre].argmin()]
 def onset(f):
    level=prob[lo]+f*(prob[pk]-prob[lo]);k=lo+np.flatnonzero(prob[lo:pk+1]>=level)[0];assert k>lo
    return np.interp(level,prob[k-1:k+1],grid[k-1:k+1])
 ms=lambda v:(v-t[j])*1000
 toe=(p.right_foot_index_y-p.right_foot_index_y.iloc[j])*100
 idwin=np.arange(j-4,j+6);assert toe.iloc[idwin].notna().all()
 name=f'F{old} → F{old-1}'
 axs[0].plot(ms(t[idwin]),toe.iloc[idwin],'o-',color=color,label=name)
 axs[1].plot(ms(grid),prob,'.-',color=color,label=name)
 rise=onset(.1);axs[1].scatter(ms(rise),np.interp(rise,grid,prob),marker='^',s=85,color=color,zorder=5)
 rows.append([old,old-1,t[i],t[j],toe.iloc[i],ms(rise),ms(onset(.2)),ms(grid[pk]),*np.interp(t[[j,i]],grid,prob)])
 print(old,'toe',toe.iloc[j-2:j+4].round(2).tolist())
for ax in axs:
 ax.axvspan(0,1000/33,color='#aab0b5',alpha=.12);ax.axvline(0,color='gray',ls='--');ax.axvline(1000/33,color='gray',ls=':');ax.legend();ax.set_xlim(-125,150)
axs[0].set_ylabel('발끝 변위 (화면 높이 %, 아래 +)');axs[1].set_ylabel('TCN 착지 확률');axs[1].set_ylim(-.03,1.03)
axs[1].set_xlabel('전방 단독 후보 기준 시간 (ms)');fig.suptitle('06번 run81 오른발 · 0 ms = 앞 후보, +30.3 ms = 기존 후보, 삼각형 = 10% 상승 시점')
fig.savefig(out/'s06_toe_tcn_pair.png',dpi=160)
a=pd.DataFrame(rows,columns=['oldF','earlyF','old','early','toe_delta','rise10_ms','rise20_ms','peak_ms','p_early','p_old'])
a.to_csv(out/'s06_toe_tcn_pair_prescore.csv',index=False);print(a.round(4).to_string(index=False))
import cv2
from PIL import Image,ImageDraw,ImageFont
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj06/run_81_side_anonymized.avi'))
scale=np.array([cap.get(3),cap.get(4)]);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
tiles={}
for col,old in enumerate((639,511)):
 i=np.flatnonzero(p.source_frame_index==old-1).item()
 q=p.iloc[i-5:i+5]
 pts=np.stack([q[[f'{leg}_{joint}_{axis}' for joint in ['hip','knee','ankle','heel','foot_index'] for axis in 'xy']].to_numpy().reshape(-1,5,2)*scale for leg in ['right','left']])
 def box(nums,pad):
    points=nums.reshape(-1,2)
    return np.maximum(0,np.floor(np.nanmin(points,0)-pad)).astype(int),np.minimum(scale,np.ceil(np.nanmax(points,0)+pad)).astype(int)
 bounds=[box(pts,12),box(pts[0,:,2:],np.array([22,19]))]
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(q.iloc[0].source_frame_index))
 for k,fr in enumerate(q.source_frame_index):
    ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==fr
    raw=b.copy()
    for leg,color in [(1,(42,161,232)),(0,(230,230,8))]:
        xy=pts[leg,k]
        for u,v in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
            if np.isfinite(xy[[u,v]]).all():cv2.line(b,tuple(xy[u].round().astype(int)),tuple(xy[v].round().astype(int)),color,2,cv2.LINE_AA)
    cv2.circle(b,tuple(pts[0,k,4].round().astype(int)),5,(217,24,224),2)
    tile=Image.new('RGB',(540,430),'#172632')
    ImageDraw.Draw(tile).text((8,6),f'F{old} to F{old-1}   |   F{fr+1}   '+{4:'EARLY',5:'BASE'}.get(k,''),font=font,fill='white')
    for l,(lo,hi) in enumerate(bounds):
        im=Image.fromarray(cv2.cvtColor(np.hstack([z[lo[1]:hi[1],lo[0]:hi[0]] for z in (raw,b)]),cv2.COLOR_BGR2RGB));im.thumbnail((536,[240,150][l]));tile.paste(im,((540-im.width)//2,[33,275][l]))
    tiles[col,k]=tile
cap.release()
seq=[]
for k in range(10):
 im=Image.new('RGB',(1080,430));im.paste(tiles[0,k]);im.paste(tiles[1,k],(540,0));seq.append(im)
seq[0].save(out/'s06_toe_pair.gif',save_all=True,append_images=seq[1:],duration=240,loop=0)
im=Image.new('RGB',(1080,860));im.paste(seq[4]);im.paste(seq[5],(0,430));im.save(out/'s06_toe_pair.jpg',quality=95)
