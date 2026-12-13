from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
root=out.parents[1]
sub='Subj11'
pose=pd.read_csv(root/'experiments/landing_gate_hybrid_v1/artifacts/raw_pose/Subj11_run63_side_10s_to_22s_mediapipe.csv').set_index('source_frame_index')
pose.index+=1
cam=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj11/run_63_side_anonymized.avi'))
wh=np.array([cam.get(3),cam.get(4)])
mat=loadmat(root/'data/twente_sensor/Subj11/locked_test_extracted/Subj11/Subj11_run_63.mat',simplify_cells=True,variable_names=['Datastr'])['Datastr']['Marker']
coord=dict(zip(mat['DataLabel'],mat['MarkerData']))
tm=np.arange(mat['MarkerData'].shape[-1])/mat['FrameRate']
sensor=pose.source_time_s.to_numpy()-.0015
mid=(pose.left_hip_x+pose.right_hip_x)/2
vsign=np.sign((pose.nose_x-mid).median())
mask=(tm>=sensor[0])&(tm<=sensor[-1])
msign=np.sign(np.nanmedian(np.concatenate([(coord[k+j][0]-coord[k+'CAL'][0])[mask] for k in 'LR' for j in ('1MT','5MT')])))
signals={}
for joint,landmark in [('heel','heel'),('toe','foot_index')]:
    v=[];m=[]
    for side,k in [('left','L'),('right','R')]:
        v.append((vsign*(pose[side+'_'+landmark+'_x']-mid)).to_numpy())
        marker=coord[k+'CAL'][0] if joint=='heel' else (coord[k+'1MT'][0]+coord[k+'5MT'][0])/2
        m.append(np.interp(sensor,tm,msign*(marker-coord['SACR'][0])))
    def norm(arr):
        arr=np.array(arr);return (arr-np.nanmedian(arr))/(np.nanpercentile(arr,95)-np.nanpercentile(arr,5))
    signals[joint]=(norm(v),norm(m))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(2,3,figsize=(13,5.7),sharey=True,layout='constrained')
frames=np.arange(-6,8); sheets=[Image.new('RGB',(1200,235),'#202d3b') for _ in frames]
rows=[];crosses=[]
for col,n in enumerate([392,417,567]):
    fs=n+frames
    pts=np.stack([pose.loc[fs,[f'{s}_{j}_{a}' for j in ['hip','knee','ankle','heel','foot_index'] for a in 'xy']].to_numpy().reshape(-1,5,2)*wh for s in ['left','right']])
    near=abs(frames)<=2
    sep=np.linalg.norm(pts[0,:,3:].mean(axis=1)-pts[1,:,3:].mean(axis=1),axis=1)
    ci=np.flatnonzero(near)[np.argmin(sep[near])];c=fs[ci];crosses.append(c)
    lo=np.maximum(0,np.nanmin(pts,axis=(0,1,2))-24).astype(int);hi=np.minimum(wh,np.nanmax(pts,axis=(0,1,2))+24).astype(int)
    cam.set(cv2.CAP_PROP_POS_FRAMES,int(fs[0]-1))
    for z,f in enumerate(fs):
        ok,img=cam.read();assert ok and round(cam.get(cv2.CAP_PROP_POS_FRAMES))==f
        raw=img.copy()
        for leg,color in [(1,(30,160,220)),(0,(250,245,20))]:
            xy=np.rint(pts[leg,z]).astype(int)
            for a,b in [(0,1),(1,2),(2,3),(3,4),(4,2)]:cv2.line(img,tuple(xy[a]),tuple(xy[b]),color,2,cv2.LINE_AA)
        im=Image.fromarray(cv2.cvtColor(np.hstack([a[lo[1]:hi[1],lo[0]:hi[0]] for a in [raw,img]]),cv2.COLOR_BGR2RGB));im.thumbnail((394,207))
        sheets[z].paste(im,(col*400,24));ImageDraw.Draw(sheets[z]).text((col*400+4,4),f'F{f}   |   candidate F{n}   |   overlap {f-c:+d}',fill='white')
    for row,(j,(vv,mm)) in enumerate(signals.items()):
        ids=pose.index.get_indexer(fs);v=vv[0,ids];ml,mr=mm[:,ids]
        assert np.isfinite([v,ml,mr]).all()
        ax=axs[row,col]
        for y,color,name in [(v,'#151827','영상 왼발'),(ml,'#008779','왼발 마커'),(mr,'#c06728','오른발 마커')]:
            ax.plot(fs,y,'.-',color=color,label=name)
        ax.axvspan(c-.5,c+.5,color='grey',alpha=.18);ax.axvline(n,color='#5c5983',ls=':',lw=.9);ax.set_title(f"F{n} · "+('뒤꿈치' if row==0 else '발끝'));ax.ticklabel_format(useOffset=False)
        for period,ix in [('before',(fs>=c-4)&(fs<c)),('after',(fs>c)&(fs<=c+4))]:
            assert ix.sum()==4
            r=[np.corrcoef(v[ix],arr[ix])[0,1] for arr in (ml,mr)]
            e=[np.mean(abs(v[ix]-arr[ix])) for arr in (ml,mr)]
            rows.append([n,c,j,period,*e,*r])
fig.supxlabel('원본 영상 프레임 · 회색은 양발 근접 중심 · 점선은 기존 후보')
fig.supylabel('골반 기준 전방 위치 (정규화)')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
fig.savefig(out/'s11_identity_curves.png',dpi=150)
cam.release()
table=pd.DataFrame(rows,columns=['frame','cross','joint','period','left_mae','right_mae','left_corr','right_corr'])
print(table.round(2).to_string(index=False))
table.to_csv(out/'s11_identity.csv',index=False)
sheets[0].save(out/'s11_identity.gif',save_all=True,append_images=sheets[1:],duration=350,loop=0)
overview=Image.new('RGB',(1200,705))
for row,shift in enumerate([-3,0,3]):
    for col,(n,c) in enumerate(zip([392,417,567],crosses)):
        im=sheets[int(c+shift-n-frames[0])]
        overview.paste(im.crop((400*col,0,400*(col+1),235)),(400*col,row*235))
overview.save(out/'s11_identity_still.jpg')
