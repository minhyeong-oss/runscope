"""Render local-only development evidence from archived predictions; no fitting or inference."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
root=here.parents[1]
out=root/'work/landing_visual_review_29'
out.mkdir(parents=True,exist_ok=True)
e=root/'experiments'
seq=np.load(e/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
prob=np.load(e/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
meta=pd.read_csv(e/'boundary_regression_v1/artifacts/development_matched_strides.csv')
allowed={'Subj05':('right','Ridge'),'Subj10':('left','Ridge'),'Subj12':('right','Hybrid')}
cases=pd.read_csv(here/'discordant_72.csv')
cases=cases.loc[[allowed.get(r.subject)==(r.side,r.winner) for r in cases.itertuples()]]
assert cases.groupby('subject').size().to_dict()=={'Subj05':8,'Subj10':4,'Subj12':17}
assert np.array_equal(seq['subjects'],prob['subjects']) and np.array_equal(seq['y'],prob['truth'])
joints=['hip','knee','ankle','heel','foot_index']
groups=[];info=[];mont=[]
for (s,run),g in cases.groupby(['subject','run']):
 assert s in allowed
 p=pd.read_csv(e/f'boundary_regression_v1/artifacts/raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv')
 cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{s}/run_{run}_side_anonymized.avi'))
 clk=p.source_time_s.to_numpy();frames=p.source_frame_index.to_numpy();assert np.all(np.diff(frames)==1) and np.allclose(np.diff(clk),1/33)
 for r in g.itertuples():
  key=f'{s}_{run}_{r.source_row}';rid=np.flatnonzero(seq['source_rows']==r.source_row).item();m=meta.iloc[r.source_row]
  assert (seq['subjects'][rid],m.subject,m.side,m.run)==(s,s,r.side,run)
  side=r.side;other='left' if side=='right' else 'right'
  onset=r.force_on_video_s; mid=np.argmin(abs(clk-onset));ids=np.arange(mid-6,mid+7);assert min(ids)>=0 and max(ids)<len(p)
  assert cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[ids[0]]))
  ims=[];mini=[];tr={}
  for n,i in enumerate(ids):
   ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==frames[i]
   h,w=b.shape[:2]
   if n==0:
    for leg in [side,other]:
     tr[leg]=p.loc[ids,[f'{leg}_{j}_{d}' for j in joints for d in ['x','y']]].to_numpy().reshape(-1,5,2)*[w,h]
    box=np.vstack([tr[side].reshape(-1,2),tr[other].reshape(-1,2)])
    x0,y0=np.maximum(np.nanmin(box,axis=0)-[35,20],[0,0]).astype(int);x1,y1=np.minimum(np.nanmax(box,axis=0)+[35,24],[w,h]).astype(int)
   orig=b[y0:y1,x0:x1].copy()
   for leg,col in [(other,(205,130,195)),(side,(12,222,252))]:
    a=tr[leg][n]
    for u,v in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
     if np.isfinite(a[[u,v]]).all():cv2.line(b,tuple(a[u].astype(int)),tuple(a[v].astype(int)),col,2,cv2.LINE_AA)
    for xy in a[np.isfinite(a).all(1)]:cv2.circle(b,tuple(xy.astype(int)),3,col,-1)
   pair=np.hstack([orig,b[y0:y1,x0:x1]])
   panel=Image.fromarray(cv2.cvtColor(pair,cv2.COLOR_BGR2RGB));panel.thumbnail((760,350))
   caption=f'{key}   {side}   F{frames[i]+1}   {1000*(clk[i]-onset):+.0f} ms'
   canvas=Image.new('RGB',(panel.width,panel.height+23),'#162632');canvas.paste(panel,(0,23));ImageDraw.Draw(canvas).text((7,5),caption,fill='white');ims.append(canvas)
   if n in [3,6,9]:mini.append(panel.crop((panel.width//2,0,panel.width,panel.height)).resize((118,100)))
  ims[0].save(out/(key+'.gif'),save_all=True,append_images=ims[1:],duration=150,loop=0)
  sheet=Image.new('RGB',(354,121),'white')
  for j,a in enumerate(mini):sheet.paste(a,(118*j,21))
  ImageDraw.Draw(sheet).text((2,0),key+'  '+side,fill='black');mont.append(sheet)
  start=m.detected_start_source_time_s;ind=np.arange(len(clk))
  pos=np.linspace(np.interp(start-.12,clk,ind),np.interp(start+m.detected_stride_duration_s,clk,ind),64)
  grid=(np.interp(pos,ind,clk)-onset)*1000
  dt=(clk[ids]-onset)*1000
  fig,axes=plt.subplots(3,1,figsize=(6.7,4.8),sharex=True,layout='constrained')
  for ax,idx,label in [(axes[0],0,'Image x (px)'),(axes[1],1,'Image y (px, down)')]:
   for leg in [side,other]:
    for k,color,j in [(3,'#1c65a2','heel'),(4,'#c46819','toe')]:
     ax.plot(dt,tr[leg][:,k,idx],color=color,ls='-' if leg==side else ':',alpha=1 if leg==side else .6,label=f'{leg} {j}')
   ax.set_ylabel(label)
  axes[0].legend(ncol=4,fontsize=7)
  for c,k in [('boundary','#2166ac'),('tcn','#bf4d20')]:axes[2].plot(grid,prob[c][rid,:,0],color=k,label='Ridge' if c=='boundary' else 'TCN')
  for value,mark,color in [(r.Ridge,'o','#2166ac'),(r.TCN,'^','#bf4d20'),(r.Hybrid,'x','#212121')]:axes[2].scatter(value,.04,marker=mark,c=color,s=45,zorder=5)
  axes[2].legend(loc='upper right',fontsize=8);axes[2].set(xlabel='ms relative to synchronized force contact',ylabel='Landing score',ylim=(-.08,1.08))
  for ax in axes:ax.axvspan(-1000/33,1000/33,color='#dcebe4',alpha=.45,zorder=0);ax.axvline(0,color='#333',ls='--');ax.set_xlim(-180,180)
  fig.suptitle(f'{key}    Ridge {r.Ridge:+.0f}   TCN {r.TCN:+.0f}   Hybrid {r.Hybrid:+.0f} ms')
  fig.savefig(out/(key+'.png'),dpi=120);plt.close(fig)
  groups.append(f'<section><h2>{key} · {side}</h2><div><img src="{key}.gif"><img src="{key}.png"></div></section>')
  horizontal=np.stack([tr[leg][:,1:,0]/w for leg in [side,other]],axis=1)
  direct=abs(np.diff(horizontal,axis=0)).mean(axis=(1,2))
  swapped=abs(horizontal[1:,::-1]-horizontal[:-1]).mean(axis=(1,2))
  flag=(swapped<.65*direct)&(direct>.03)
  info.append(dict(swap_screen=bool(flag.any()), flagged_steps=int(flag.sum()),key=key,subject=s,run=run,side=side,Ridge=r.Ridge,TCN=r.TCN,Hybrid=r.Hybrid,shift=r.shift,heel_toe_min_vis=p.loc[ids,[f'{side}_{j}_visibility' for j in joints[-2:]]].min().min()))
 cap.release()
for i in range(0,len(mont),10):
 sh=Image.new('RGB',(708,121*((min(10,len(mont)-i)+1)//2)),'white')
 for j,a in enumerate(mont[i:i+10]):sh.paste(a,(j%2*354,j//2*121))
 sh.save(out/f'contact_{i}.jpg')
pd.DataFrame(info).to_csv(out/'cases.csv',index=False)
(out/'index.html').write_text('<meta charset="utf-8"><title>착지 29보폭</title><style>body{font:16px sans-serif;margin:2em}section{border-top:1px solid #ccc}section div{display:flex;align-items:center;flex-wrap:wrap}img{width:min(48%,760px);height:auto}@media(max-width:780px){img{width:100%}}</style><h1>힘판 접지 전후 29보폭</h1><p>왼쪽은 13개 원본 프레임의 느린 반복 재생(원본·관절선 병렬). 노랑은 대상 발, 보라는 반대 발. 오른쪽의 실선은 대상 발, 점선은 반대 발. 0 ms는 영상에 정렬된 힘판 접지, 음영은 ±1프레임. 확률 그래프 아래 원=Ridge, 삼각형=TCN, ×=혼합 모델의 착지 시점. Ridge 값은 경계 회귀에서 만든 단계 점수다.</p>'+''.join(groups))
