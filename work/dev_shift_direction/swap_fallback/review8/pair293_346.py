from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[3]
d=pd.read_csv(out.parent/'prescore.csv').query('switch and source_row in [293,346]')
assert len(d)==2 and not set(d.subject)&{'Subj04','Subj11'}
w=pd.read_csv(root/'work/dev_pose_warning/video_intervals.csv')
poses={};tiles={};strips={};rows=[]
for r in d.itertuples():
 s=r.subject;n=r.source_row
 p=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/{s}_run{r.run}_side_10s_to_22s_mediapipe.csv')
 clk=p.source_time_s.to_numpy();fr=p.source_frame_index.to_numpy()
 poses[n]=(p,clk,fr)
 candidates=set()
 for ev in w[(w.subject==s)&(w.run==r.run)].itertuples(): candidates.update(range(ev.start_frame_0,ev.end_frame_0))
 hits=[i for i in range(len(clk)-1) if fr[i] in candidates and r.H-1e-9<=(clk[i]+clk[i+1])/2<=r.R+1e-9]
 assert hits
 anchor=hits[0];half=max(5,int(np.ceil((r.R-r.H)*33))+2);ii=np.arange(anchor-half,anchor+half+2)
 ii=ii[(ii>=0)&(ii<len(p))]
 xy=np.stack([p.loc[ii,[f'{leg}_{j}_{a}' for j in ('hip','knee','ankle','heel','foot_index') for a in 'xy']].to_numpy().reshape(-1,5,2) for leg in ('right','left')],axis=1)
 assert r.side=='left'
 cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{s}/run_{r.run}_side_anonymized.avi'))
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(fr[ii[0]]));frames=[]
 for i in ii:
    ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==fr[i];frames.append(b)
 cap.release();h,width=b.shape[:2];pts=xy*[width,h];box=pts.reshape(-1,2)
 x0,y0=np.maximum(np.nanmin(box,axis=0)-[32,10],0).astype(int);x1,y1=np.minimum(np.nanmax(box,axis=0)+[32,22],[width,h]).astype(int)
 local={}
 for k,(i,b) in enumerate(zip(ii,frames)):
    raw=b.copy()
    for leg,col in zip(pts[k],[(220,120,205),(10,235,255)]):
        for a,z in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
            if np.isfinite(leg[[a,z]]).all():cv2.line(b,tuple(leg[a].astype(int)),tuple(leg[z].astype(int)),col,2,cv2.LINE_AA)
    img=Image.fromarray(cv2.cvtColor(np.hstack([v[y0:y1,x0:x1] for v in [raw,b]]),cv2.COLOR_BGR2RGB));img.thumbnail((470,166))
    tile=Image.new('RGB',(480,192),'#1b2631');tile.paste(img,((480-img.width)//2,23))
    label=' WARN' if i in hits or i-1 in hits else ''
    ImageDraw.Draw(tile).text((6,4),f'{s[-2:]} run{r.run} #{n}  F{fr[i]+1}  H{1000*(clk[i]-r.H):+.0f}ms  R{1000*(clk[i]-r.R):+.0f}ms'+label,fill='orange' if label else 'white')
    local[i-anchor]=tile
 tiles[n]=local
 for i in hits:
    t=(clk[i]+clk[i+1])/2
    delta=(xy[i+1-ii[0],:,3,0]-xy[i-ii[0],:,3,0])*100
    rows.append(dict(source_row=n,subject=s,run=r.run,F1=fr[i]+1,F2=fr[i+1]+1,after_H=(t-r.H)*1000,before_R=(r.R-t)*1000,left_dx=delta[1],right_dx=delta[0]))
 strip=Image.new('RGB',(480*4,192))
 for k in range(4):strip.paste(local.get(k-1,Image.new("RGB",(480,192))),(480*k,0))
 strips[n]=strip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
ims=[]
for k in range(-5,7):
 im=Image.new('RGB',(960,192))
 for j,n in enumerate([293,346]):im.paste(tiles[n][k],(j*480,0))
 ims.append(im)
ims[0].save(out/'pair293_346.gif',save_all=True,append_images=ims[1:],duration=260,loop=0)
sheet=Image.new('RGB',(1920,384))
for j,n in enumerate([293,346]):sheet.paste(strips[n],(0,j*192))
sheet.save(out/'pair293_346.jpg')
exp=root/'experiments'
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
comp=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
meta=pd.read_csv(exp/'boundary_regression_v1/artifacts/development_matched_strides.csv',usecols=['detected_start_source_time_s','detected_stride_duration_s'])
fig,axes=plt.subplots(3,2,figsize=(11,7),layout='constrained',sharex=True,sharey='row')
for col,r in enumerate(d.itertuples()):
 n=r.source_row; p,clk,fr=poses[n]; z=next(v for v in rows if v['source_row']==n);i=np.flatnonzero(fr==z['F1']-1).item()
 center=(clk[i]+clk[i+1])/2; times=(clk-center)*1000
 mask=abs(times)<180
 for a,dim in enumerate('xy'):
    ax=axes[a,col]
    for leg,style in [('left','-'),('right','--')]:
        for j,color in [('heel','#215da1'),('foot_index','#be651a')]:
            v=p[f'{leg}_{j}_{dim}'].to_numpy()*100
            ax.plot(times[mask],v[mask],color=color,ls=style,marker='.',ms=3)
    ax.set_ylabel('영상 '+('너비' if a==0 else '높이')+' (%)')
 m=meta.iloc[n];start=m.detected_start_source_time_s
 grid=np.linspace(max(clk[0],start-.12),min(clk[-1],start+m.detected_stride_duration_s),64)
 idx=np.flatnonzero(seq['source_rows']==n).item()
 assert seq['subjects'][idx]==comp['subjects'][idx]==r.subject and seq['runs'][idx]==r.run and seq['sides'][idx]=='left'
 prob=comp['tcn'][idx,:,0]
 axes[2,col].plot((grid-center)*1000,prob,color='#783f85',marker='.',ms=3)
 axes[2,col].set(ylabel='TCN 착지 확률',ylim=(-.02,1.02),xlabel='경고 프레임 쌍 중점 기준 (ms)')
 for ax in axes[:,col]:
    ax.axvspan(times[i],times[i+1],color='#e2b85f',alpha=.23)
    ax.axvline((r.H-center)*1000,color='#128067');ax.axvline((r.R-center)*1000,color='#444',ls=':')
    ax.set_xlim(-145,145)
 axes[0,col].set_title(f'#{n} · F{z["F1"]}–{z["F2"]}')
 print(z); print(n,'prob H R',np.interp([r.H,r.R],grid,prob),'peak',round(1000*(grid[prob.argmax()]-center),1),prob.max())
 for leg in ['left','right']:
    print(leg,[(j,round(100*(p[f'{leg}_{j}_x'][i+1]-p[f'{leg}_{j}_x'][i]),1)) for j in ['heel','foot_index']])
fig.suptitle('08번 run99 / 10번 run63 · 파랑 뒤꿈치 / 주황 발끝 · 실선 왼발 / 파선 오른발\n음영: 경고 프레임 쌍 · 초록 세로선: 하이브리드 · 회색 세로 점선: Ridge')
fig.savefig(out/'pair293_346_curves.png',dpi=155)
# Attach only the two archived timing errors after rendering.
print(pd.read_csv(out.parent/'scored.csv',usecols=['source_row','Rerr','Herr']).query('source_row in [293,346]').to_string(index=False))
