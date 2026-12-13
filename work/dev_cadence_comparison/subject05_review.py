from pathlib import Path
import sys,cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
root=out.parents[1];sys.path.insert(0,str(root/'experiments/hybrid_v1/src'))
import evaluate_hybrid as h
picks=pd.read_csv(out/'subject_budget77_prescore.csv').query("subject=='Subj05'").reset_index(drop=True)
assert len(picks)==13 and picks.local30.sum()==4
idx=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
p=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=pd.read_csv(out/'prescore.csv').set_index('source_row')
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15)
metrics=[];panels={}
for rank,pick in enumerate(picks.itertuples(),1):
 n=pick.source_row;r=d.loc[n];assert r.subject=='Subj05'
 clock=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/Subj05_run{r.run}_side_10s_to_22s_mediapipe.csv')
 t=clock.source_time_s.to_numpy();a=np.argmin(abs(t-r.H));z=clock.iloc[a-4:a+5];assert len(z)==9
 cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/Subj05/run_{r.run}_side_anonymized.avi'))
 scale=np.array([cap.get(3),cap.get(4)])
 legs=[r.side,'left' if r.side=='right' else 'right']
 pts=np.array([z[[f'{leg}_{j}_{k}' for j in ['hip','knee','ankle','heel','foot_index'] for k in 'xy']].to_numpy().reshape(9,5,2)*scale for leg in legs])
 mid=pts[:,:,3:].mean(axis=2);delta=mid[0]-mid[1];dist=np.linalg.norm(delta,axis=-1);length=np.linalg.norm(pts[0,:,3]-pts[0,:,4],axis=-1)
 close=1/(1+dist/np.maximum(length,1));b=2+np.nanargmax(close[2:7]);assert np.isclose(close[b],pick.overlap)
 i=np.flatnonzero(idx==n).item();assert p['subjects'][i]=='Subj05'
 prob=p['tcn'][i,:,0];grid=np.linspace(max(t[0],r.start-.12),min(t[-1],r.start+r.duration),64)
 metrics.append(dict(source_row=n,run=r.run,side=r.side,rank=rank,flag=pick.local30,close=close[b],dist_px=dist[b],foot_px=length[b],dx=delta[b,0],dy=delta[b,1],ratio=dist[b]/length[b],pH=np.interp(r.H,grid,prob)))
 ts=(z.source_time_s.to_numpy()-r.H)*1000
 fig,axs=plt.subplots(1,3,figsize=(6.85,1.85),dpi=110,layout='constrained')
 for k,ax in enumerate(axs[:2]):
    for j,c in [(3,'#147aab'),(4,'#d97926')]:
        ax.plot(ts,pts[0,:,j,k]-pts[0,4,j,k],'.-',color=c,ms=3)
    ax.set(title=['Heel / toe X (px)','Heel / toe Y (px)'][k],ylim=(-115,115))
 axs[2].plot((grid-r.H)*1000,prob,color='#644995');axs[2].set(title='TCN landing probability',ylim=(-.03,1.03))
 for ax in axs:
    ax.set_xlim(-140,140);ax.axvline(0,color='gray',ls=':');ax.tick_params(labelsize=8);ax.set_xlabel('ms from H',fontsize=8)
 fig.canvas.draw();plot=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy());plt.close(fig)
 box=pts.reshape(-1,2);lo=np.maximum(np.nanmin(box,axis=0)-15,0).astype(int);hi=np.minimum(np.nanmax(box,axis=0)+15,scale).astype(int)
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(z.iloc[0].source_frame_index));panels[n]=[]
 for k,rr in enumerate(z.itertuples()):
    ok,bgr=cap.read();assert ok and int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))-1==rr.source_frame_index
    for leg,col in [(1,(30,160,245)),(0,(235,235,0))]:
        xy=pts[leg,k]
        for u,v in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
            if np.isfinite(xy[[u,v]]).all():cv2.line(bgr,tuple(xy[u].astype(int)),tuple(xy[v].astype(int)),col,2,cv2.LINE_AA)
    im=Image.fromarray(cv2.cvtColor(bgr[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_BGR2RGB));im.thumbnail((238,169))
    tile=Image.new('RGB',(1000,209),'#182832');tile.paste(im,((240-im.width)//2,27));tile.paste(plot,(244,3))
    draw=ImageDraw.Draw(tile);draw.text((4,3),f'#{n}  run{r.run}  {r.side}  rank {rank}',font=font,fill='white')
    draw.text((4,190),f'H {ts[k]:+.0f} ms   score {close[b]:.3f}',font=font,fill='#85ede4')
    panels[n].append(tile)
 cap.release()
m=pd.DataFrame(metrics);m.to_csv(out/'subject05_visual_prescore.csv',index=False)
# Outcome is added only after all signal panels and numerical measurements are finalized.
ref=pd.read_csv(out.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=['subject','source_row','Herr']).query("subject=='Subj05'")
m=m.merge(ref,on='source_row',validate='one_to_one');err=m.Herr.abs()>1000/33+1e-9
m['group']=np.select([err&m.flag,err&~m.flag],['found','missed'],default='control')
m.to_csv(out/'subject05_visual_scored.csv',index=False)
for group,g in m.groupby('group'):
 stack=[]
 for k in range(9):
    canvas=Image.new('RGB',(1000,209*len(g)),'white')
    for j,n in enumerate(g.source_row):canvas.paste(panels[n][k],(0,209*j))
    stack.append(canvas)
 stack[4].save(out/f'subject05_{group}.png')
 stack[0].save(out/f'subject05_{group}.gif',save_all=True,append_images=stack[1:],duration=230,loop=0)
print(m.round(2).to_string(index=False))
print(m.groupby('group')[['close','dist_px','foot_px','ratio','pH']].median().round(2))
