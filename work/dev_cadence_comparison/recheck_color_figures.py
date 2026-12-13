from pathlib import Path
import cv2,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
out=Path(__file__).resolve().parent;root=out.parents[1]
a=pd.read_csv(out/'recheck_color_78.csv')
opens=pd.read_csv(out/'recheck_color_prescore.csv')
states=pd.read_csv(out/'dev_bilateral_assignments.csv')
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(7,2,figsize=(12,14),sharex=True,layout='constrained')
samples=[];vignettes={}
for row,((sub,run),g) in enumerate(a.groupby(['subject','run'])):
    op=opens.query('subject==@sub and run==@run')
    st=states.query('subject==@sub and run==@run').reset_index(drop=True)
    for ax,part in zip(axes[row],['shoe','shin']):
        x=st.frame.iloc[op.i].to_numpy()
        ax.plot(x,op[part+'_keep'],color='#118985',label='유지 거리')
        ax.plot(x,op[part+'_swap'],color='#b95324',label='교환 거리')
        z=op[op.i.isin(g['last'])]
        ax.scatter(st.frame.iloc[z.i],z[part+'_keep'],s=13,color='#118985')
        ax.scatter(st.frame.iloc[z.i],z[part+'_swap'],s=13,color='#b95324')
        ax.set_title(f'{sub[-2:]}번 run{run} · '+('신발' if part=='shoe' else '정강이'))
    pose=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_{run}_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)])
    pts=np.stack([pose[[f'{s}_{j}_{axis}' for j in ['hip','knee','ankle','heel','foot_index'] for axis in 'xy']].to_numpy().reshape(-1,5,2)*wh for s in ['left','right']],axis=1)
    needed=set()
    for r in g.itertuples():
        for center in [r.anchor,r.last,r.i]:needed.update(range(max(0,center-3),min(len(st),center+4)))
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(st.frame.iloc[0])-1)
    tiles={}
    for i in range(len(st)):
        ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==st.frame.iloc[i]
        if i not in needed:continue
        xy=pts[i]
        both=pts[max(0,i-2):i+3].reshape(-1,2)
        if not np.isfinite(both).any():tiles[i]=np.zeros((170,360,3),np.uint8);continue
        lo=np.maximum(0,np.nanmin(both,axis=0)-18).astype(int);hi=np.minimum(wh,np.nanmax(both,axis=0)+18).astype(int)
        patches=[]
        for sw in [False,bool(st.recheck.iloc[i])]:
            b=img.copy()
            for side,color in [(1,(25,155,238)),(0,(240,244,5))]:
                q=xy[side].copy()
                if sw:q[1:]=xy[1-side,1:]
                for u,v in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
                    seg=q[[u,v]]
                    if np.isfinite(seg).all():cv2.line(b,*np.rint(seg).astype(int),color,2,cv2.LINE_AA)
            patches.append(b[lo[1]:hi[1],lo[0]:hi[0]])
        im=np.hstack(patches);tile=np.zeros((170,360,3),np.uint8);scale=min(360/im.shape[1],170/im.shape[0]);small=cv2.resize(im,None,fx=scale,fy=scale)
        y,x=(170-small.shape[0])//2,(360-small.shape[1])//2
        tile[y:y+small.shape[0],x:x+small.shape[1]]=small;tiles[i]=tile
    cap.release()
    for event,r in enumerate(g.itertuples()):
        seq=[]
        for delta in range(-3,4):
            canvas=np.full((224,1080,3),35,np.uint8)
            for j,(label,center) in enumerate([('Initial reference',r.anchor),('Latest color check',r.last),('Contact candidate',r.i)]):
                i=int(np.clip(center+delta,0,len(st)-1));canvas[48:218,360*j:360*(j+1)]=tiles[i]
                cv2.putText(canvas,f'{label}  F{st.frame.iloc[i]}',(360*j+4,40),0,.49,(245,245,245),1,cv2.LINE_AA)
            cv2.putText(canvas,f'{sub} run{run} {r.side}   F{r.frame}    |   each panel: original / recheck    |   left=cyan',(5,17),0,.47,(240,240,240),1,cv2.LINE_AA)
            seq.append(canvas)
        vignettes[r.Index]=seq
        if event==0:samples.append(seq[3])
axes[-1,0].set_xlabel('영상 프레임');axes[-1,1].set_xlabel('영상 프레임')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
fig.savefig(out/'recheck_color_distances.png',dpi=135)
cv2.imwrite(str(out/'recheck_anchor_examples.jpg'),np.vstack(samples))
for sub,g in a.groupby('subject'):
    writer=cv2.VideoWriter(str(out/f'recheck_cases_{sub}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),4,(1080,224))
    assert writer.isOpened()
    for i in g.index:
        for im in vignettes[i]:writer.write(im)
    writer.release()
