from pathlib import Path
import sys,cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw,ImageFont
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
d=pd.read_csv(out/'s05_candidate_prescore.csv')
base=pd.read_csv(out/'s05_components_prescore.csv')
rows=[];tiles={}
joints=['hip','heel','foot_index']
colors=['#d058a3','#1684aa','#d68b26']
fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for j,r in enumerate(d.itertuples()):
 assert (r.id,r.run) in [(15,63),(69,99),(81,99)] and r.subject=='Subj05' and r.side=='right'
 pose=pd.read_csv(br.POSE_ROOT/f'Subj05_run{r.run}_side_10s_to_22s_mediapipe.csv')
 v=np.argmin(abs(pose.source_time_s-r.visual));inds=np.arange(v-2,v+4)
 cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/Subj05/run_{r.run}_side_anonymized.avi'))
 w,h=cap.get(3),cap.get(4);frames=[]
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(pose.source_frame_index.iloc[inds[0]]))
 for i in inds:
    ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==pose.source_frame_index.iloc[i];frames.append(b)
 cap.release()
 coords=np.stack([pose[[f'right_{k}_x',f'right_{k}_y']].interpolate(limit_direction='both').values*[w,h] for k in joints],axis=1)
 assert np.isfinite(coords[v-4:v+6]).all()
 dy=coords[v+1,:,1]-coords[v,:,1];sdy=np.diff(savgol_filter(coords[:,:,1],9,2,axis=0)[v:v+2],axis=0)[0]
 coeff=[]
 for u,wt in zip([1,2],[.25,.13]):
    signal=coords[:,u,1]-coords[:,0,1];iqr=np.subtract(*np.nanpercentile(signal,[75,25]));coeff.append(wt/iqr)
 contrib=np.array([-sdy[0]*sum(coeff),sdy[1]*coeff[0],sdy[2]*coeff[1]])
 q=base[base.id==r.id];delta=np.diff(q[['heel_y','toe_y']].sum(axis=1)).item();assert abs(delta-contrib.sum())<1e-8
 for u,k in enumerate(joints):
    rows.append([r.id,k,dy[u],sdy[u],contrib[u]])
    for ax,val in zip(axs,[dy[u],contrib[u]]):ax.bar(j+.23*(u-1),val,width=.22,color=colors[u],label=['Hip','Heel','Toe'][u] if j==0 else None)
 # Fixed crops in image coordinates for direct frame-to-frame comparison at the shoe and hip.
 boxes=[]
 for js,pad in [([0],(64,52)),([1,2],(34,32))]:
    pts=coords[inds][:,js].reshape(-1,2);lo=np.maximum(0,np.floor(pts.min(axis=0)-pad)).astype(int);hi=np.minimum([w,h],np.ceil(pts.max(axis=0)+pad)).astype(int)
    boxes.append((lo,hi))
 tiles[r.id]=[]
 for k,(i,b) in enumerate(zip(inds,frames)):
    tile=Image.new('RGB',(246,278),'#17222a');draw=ImageDraw.Draw(tile);draw.text((5,3),f'#{r.id}  F{int(pose.source_frame_index.iloc[i])+1}  ({k-2:+d})',fill='white')
    for l,(lo,hi) in enumerate(boxes):
        crop=b[lo[1]:hi[1],lo[0]:hi[0]].copy()
        for a,buf in enumerate([crop,crop.copy()]):
            if a:
                for u in ([0] if l==0 else [1,2]):
                    xy=tuple(np.rint(coords[i,u]-lo).astype(int));cv2.circle(buf,xy,4,[(163,88,208),(170,132,22),(38,139,214)][u],2,cv2.LINE_AA)
                if l:cv2.line(buf,*[tuple(np.rint(coords[i,u]-lo).astype(int)) for u in [1,2]],(175,175,175),1)
            im=Image.fromarray(cv2.cvtColor(buf,cv2.COLOR_BGR2RGB));im.thumbnail((240,62));tile.paste(im,((246-im.width)//2,20+64*(2*l+a)))
    tiles[r.id].append(tile)
for ax in axs:
 ax.axhline(0,color='#444',lw=.8);ax.set_xticks(range(3),['#15','#69','#81'])
axs[0].set_title('Pose displacement (px, down = positive)');axs[1].set_title('Contribution to filtered vertical score change')
axs[0].legend();fig.savefig(out/'s05_vertical_contributions.png',dpi=160)
def sheet(ks):
 canvas=Image.new('RGB',(246*len(ks),278*3))
 for j,n in enumerate([15,69,81]):
    for c,k in enumerate(ks):canvas.paste(tiles[n][k],(246*c,278*j))
 return canvas
sheet([1,2,3,4]).save(out/'s05_vertical_frames.png')
anim=[sheet([k]) for k in range(6)];anim[0].save(out/'s05_vertical_frames.gif',save_all=True,append_images=anim[1:],duration=280,loop=0)
m=pd.DataFrame(rows,columns=['id','point','dy_px','filtered_dy_px','score_contribution']);m.to_csv(out/'s05_vertical_prescore.csv',index=False);print(m.round(4).to_string(index=False))
