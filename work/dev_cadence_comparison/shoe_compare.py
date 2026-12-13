"""End each uninterrupted vote-swap episode at its first visible horizontal shoe gap."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter,find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
votes=pd.read_csv(out/'multi_open_votes.csv')
tracks=pd.read_csv(out/'dev_bilateral_assignments.csv')
import cv2, json, html
from PIL import Image,ImageDraw
dest=out/'shoe_compare';dest.mkdir(exist_ok=True)
pr=pd.read_csv(out/'first_shoe_separation_candidates.csv')
blind=[]
for sub,side,th in [('Subj08','right',17),('Subj10','left',19)]:
    run=99
    p=pd.read_csv(br.POSE_ROOT/f'{sub}_run99_side_10s_to_22s_mediapipe.csv')
    f=p.source_frame_index.to_numpy()+1
    v=votes.query('subject==@sub and run==99')
    cont=tracks.query('subject==@sub and run==99').continuous.to_numpy(bool)
    at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
    gap=(v.swap-v.keep).to_numpy()[k]
    swap=(at>=0)&(abs(gap)>=th)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
    cap=cv2.VideoCapture(str(out.parents[1]/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_99_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)])
    a=np.stack([p[[f'{s}_{j}_{c}' for j in ['knee','ankle','heel','foot_index'] for c in 'xy']].to_numpy().reshape(-1,4,2)*wh for s in ['left','right']],axis=1)
    b=a.copy();b[swap]=a[swap,::-1]
    shoe=a[:,:,2:,0]
    sep=(shoe[:,0].max(1)<shoe[:,1].min(1))|(shoe[:,1].max(1)<shoe[:,0].min(1))
    leg=int(side=='right'); direction=br.detect_contacts(p,side)[2]
    frames=[386,429,623] if sub=='Subj08' else pr.query('subject==@sub and run==99 and side==@side and model=="vote"').frame.tolist()
    for fr in frames:
        i=np.searchsorted(f,fr);ids=np.arange(max(0,i-8),min(len(f),i+7))
        hyp=[a,b]; names=['base','vote']
        # Post-separation reference: last transition from overlap to separation up to peak, within clip.
        opens=ids[(ids>0)&sep[ids]&~sep[np.maximum(ids-1,0)]&(ids<=i)]
        opening=int(opens[-1]) if len(opens) else None
        def front(h,n):return direction*(h[n,leg,2,0]-h[n,1-leg,2,0])>0
        rec=dict(sub=sub,frame=fr,opening=f[opening] if opening is not None else None,swapped=int(swap[i]),base_front=int(front(a,i)),vote_front=int(front(b,i)))
        for h,name in zip(hyp,names):
            rec[name+'_jump']=np.linalg.norm(np.diff(h[ids,leg,2],n=2,axis=0),axis=1).max()
            rec[name+'_frontseq']='' if opening is None else ''.join('F' if front(h,n) else 'B' for n in range(opening,i+1))
        blind.append(rec)
        chart=np.full((165,690,3),255,np.uint8)
        xs=np.linspace(42,665,len(ids)).astype(int)
        hips=(p.left_hip_x+p.right_hip_x).to_numpy()*wh[0]/2
        y=direction*(a[ids,:,2,0]-hips[ids,None]);lim=max(np.nanmax(abs(y)),1)
        for h,offset,title in [(a,42,'BASE'),(b,123,'VOTE')]:
            cv2.putText(chart,title,(0,offset),0,.35,(25,25,25),1)
            for l,col in enumerate([(242,145,25),(0,172,185)]):
                ys=offset-30*direction*(h[ids,l,2,0]-hips[ids])/lim
                for k in range(1,len(xs)):
                    if np.isfinite(ys[k-1:k+1]).all(): cv2.line(chart,(xs[k-1],round(ys[k-1])),(xs[k],round(ys[k])),col,2)
        allpts=a[ids].reshape(-1,2);lo=np.maximum(0,np.nanmin(allpts,axis=0)-24).astype(int);hi=np.minimum(wh,np.nanmax(allpts,axis=0)+24).astype(int)
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[ids[0]]-1));imgs=[]
        for t,n in enumerate(ids):
            ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==f[n]
            rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB);canvas=Image.new('RGB',(690,387),'#213040');draw=ImageDraw.Draw(canvas)
            draw.text((8,3),f'{sub} F{f[n]}   peak F{fr}    gap={int(sep[n])} swap={int(swap[n])}    left=orange right=cyan',fill='white')
            for c,(h,name) in enumerate([(None,'VIDEO'),(a,'BASE'),(b,'VOTE')]):
                view=rgb.copy()
                if h is not None:
                    for l,col in enumerate([(242,145,25),(0,205,218)]):
                        if not np.isfinite(h[n,l]).all(): continue
                        xy=h[n,l].round().astype(int)
                        cv2.polylines(view,[xy],False,col,2);cv2.circle(view,tuple(xy[2]),5,col,-1)
                crop=Image.fromarray(view[lo[1]:hi[1],lo[0]:hi[0]]);crop.thumbnail((225,178));canvas.paste(crop,(230*c,42));draw.text((230*c+5,23),name,fill='white')
            ch=chart.copy();cv2.line(ch,(xs[t],0),(xs[t],164),(100,100,100),1);canvas.paste(Image.fromarray(ch),(0,222));imgs.append(canvas)
        key=f'{sub}_{fr}';imgs[i-ids[0]].save(dest/(key+'.jpg'))
        imgs[0].save(dest/(key+'.gif'),save_all=True,append_images=imgs[1:],duration=280,loop=0)
    cap.release()
features=pd.DataFrame(blind);features.to_csv(dest/'video_only.csv',index=False)
# Only now score the saved events using the original one-to-one matching.
gt=pd.read_csv(out/'multi_open_event_scores.csv')
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv')
pr=pr.merge(ex[['subject','run','window_index_0based']].drop_duplicates().assign(ex=True),how='left').query('ex.isna()')
g=gt.query('subject=="Subj10" and run==99 and side=="left"').copy()
for model in ['base','vote','stop']:
    z=pr.query('subject=="Subj10" and run==99 and side=="left" and model==@model')
    e=abs(z.time.to_numpy()[:,None]-g.video_clock_s.to_numpy());ok=e<=1/33+1e-9
    a,b=linear_sum_assignment(np.where(ok,e,10000));g[model]=0
    g.iloc[b[ok[a,b]],g.columns.get_loc(model)]=z.frame.to_numpy()[a[ok[a,b]]]
wanted=g.query('base==0 and vote>0')
print(wanted[['vote','stop']].to_string(index=False))
assert len(wanted)==12 and (wanted.stop>0).sum()==1
outcomes={('Subj10',r.vote):('유지' if r.stop else '다시 놓침') for r in wanted.itertuples()}
for fr in [386,429,623]:outcomes['Subj08',fr]='종료 후 복구'
rows=[]
for r in blind:
    key=r['sub'],r['frame']
    if key in outcomes: rows.append(dict(**r,outcome=outcomes[key]))
df=pd.DataFrame(rows);print(df.to_string(index=False))
parts=['<!doctype html><meta charset=utf-8><title>run99 신발 추적</title><style>body{font:16px system-ui;margin:2em} img{max-width:100%} article{display:inline-block;margin:6px}</style><h1>run99 분리 전후 신발 추적</h1><p>원본 / 기존 / 투표 보정. 주황 왼발 · 청록 오른발. 아래 두 곡선은 골반 기준 양발 뒤꿈치 전방 위치이며 위쪽이 전방입니다. 세로선은 현재 프레임입니다.</p>']
for r in rows:
    key=f"{r['sub']}_{r['frame']}";parts.append(f"<article><h3>{key} · {r['outcome']}</h3><img loading=lazy src='{key}.gif'></article>")
(dest/'index.html').write_text(''.join(parts))
thumb=Image.new('RGB',(3*345,5*194))
for ix,r in enumerate(rows):
    im=Image.open(dest/f"{r['sub']}_{r['frame']}.jpg");thumb.paste(im.resize((345,194)),((ix%3)*345,(ix//3)*194))
thumb.save(dest/'overview.jpg')
