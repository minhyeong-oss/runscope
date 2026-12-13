from pathlib import Path
import sys
import numpy as np,pandas as pd,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.signal import savgol_filter
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
sub='Subj08';run=99
p=pd.read_csv(br.POSE_ROOT/'Subj08_run99_side_10s_to_22s_mediapipe.csv')
f=p.source_frame_index.to_numpy()+1
cont=pd.read_csv(out/'dev_bilateral_assignments.csv').query("subject=='Subj08' and run==99").continuous.to_numpy(bool)
v=pd.read_csv(out/'multi_open_votes.csv').query("subject=='Subj08' and run==99")
at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
gap=(v.swap-v.keep).to_numpy()[k]
mask=(at>=0)&(abs(gap)>=17)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
q=p.copy()
for j in ['knee','ankle','heel','foot_index']:
 for a in ['x','y','z','visibility']:
    cols=[f'{s}_{j}_{a}' for s in ['left','right']]
    q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
def components(p):
    peaks,score,d=br.detect_contacts(p,'right')
    get=lambda k:br.interpolate_column(p,k)
    raws=[d*(get('right_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('right_heel_y')-get('right_hip_y'),get('right_foot_index_y')-get('right_hip_y')]
    z=np.array([br.robust_z(a)*w for a,w in zip(raws,[.62,.25,.13])])
    parts=savgol_filter(z,9,2)
    assert np.allclose(score,parts.sum(axis=0))
    return peaks,np.vstack([parts,score]),np.array(raws)
pk0,b,r0=components(p);pk1,c,r1=components(q)
pairs=[(383,386),(426,429),(556,557),(621,623),(644,645)]
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
from scipy.signal import find_peaks
median=np.nanmedian(r0,axis=1,keepdims=True)
iqr=np.maximum(np.diff(np.nanpercentile(r0,[25,75],axis=1),axis=0).reshape(3,1),1e-6)
def frozen(raw):
    terms=savgol_filter((raw-median)/iqr*np.array([.62,.25,.13])[:,None],9,2)
    return np.vstack((terms,terms.sum(axis=0)))
fixed=frozen(r1)
assert np.allclose(frozen(r0),b)
fps=float(p.fps.iloc[0])
def peaks(scores):
    return find_peaks(scores[-1],distance=round(.55*fps),prominence=.35)[0]
assert np.array_equal(peaks(b),pk0) and np.array_equal(peaks(c),pk1)
pairs = [(383,386),(426,429),(621,623)]
from io import BytesIO
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj08/run_99_side_anonymized.avi'))
wh=np.array([cap.get(3),cap.get(4)])
direction=br.detect_contacts(p,'right')[2]
sidecols=['left','right']
colors=[(245,165,30),(20,235,245)]
def points(pose,ids):
    return np.stack([pose.iloc[ids][[f'{s}_{j}_{a}' for j in ['knee','ankle','heel','foot_index'] for a in 'xy']].to_numpy().reshape(len(ids),4,2)*wh for s in sidecols],axis=1)
def plot_image(fig):
    buf=BytesIO()
    fig.savefig(buf,format='png',dpi=95)
    buf.seek(0)
    return Image.open(buf).convert('RGB')
records=[]
for old,late in pairs:
    i,j=np.searchsorted(f,[old,late])
    ids=np.arange(i-6,j+7)
    def picked(score):
        peak,=np.intersect1d(peaks(score),ids)
        return f[peak]
    def margin(scores):
        return scores[-1,j]-scores[-1,i]
    contributions=[]
    for n in np.arange(i-4,j+5):
        if not mask[n]: continue
        single=r0.copy()
        single[0,n]=r1[0,n]
        undo=r1.copy()
        undo[0,n]=r0[0,n]
        shift=margin(frozen(single))-margin(b)
        contributions.append(shift)
        records.append((old,late,f[n],shift,picked(frozen(single)),picked(frozen(undo))))
    forward=r0.copy();forward[0]=r1[0]
    assert np.isclose(sum(contributions),margin(frozen(forward))-margin(b))
    pts=points(p,ids); post=points(q,ids)
    lo=np.maximum(0,np.nanmin(pts,axis=(0,1,2))-22).astype(int)
    hi=np.minimum(wh,np.nanmax(pts,axis=(0,1,2))+22).astype(int)
    fig,axs=plt.subplots(2,1,figsize=(4.2,3.4),sharex=True,sharey=True,layout='constrained')
    cursors=[]
    for ax,title,pose in zip(axs,['기존','17표 좌우 보정'],[p,q]):
        hip=(pose.left_hip_x+pose.right_hip_x)/2
        for side,color,label in zip(sidecols,['#ca7710','#008899'],['왼발','오른발']):
            ax.plot(f[ids],(direction*(pose[side+'_heel_x']-hip)).to_numpy()[ids]*wh[0],'.-',color=color,label=label)
        for n in ids[mask[ids]]: ax.axvspan(f[n]-.5,f[n]+.5,color='#cabae3',alpha=.32)
        ax.set_title(title,fontsize=10)
        ax.set_ylabel('전방 거리(px)')
        cursors.append(ax.axvline(old,color='k',ls='--'))
    axs[0].legend(ncol=2,fontsize=7);axs[-1].set_xlabel('영상 프레임')
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[ids[0]]-1))
    frames=[];thumbs=[]
    for h,n in enumerate(ids):
        ok,rgb=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==f[n]
        rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
        views=[]
        for title,data in [('VIDEO',None),('BEFORE',pts),('AFTER',post)]:
            img=rgb.copy()
            if data is not None:
                for leg,xy in enumerate(data[h]):
                    xy=np.rint(xy).astype(int)
                    for a,z in [(0,1),(1,2),(2,3)]:cv2.line(img,tuple(xy[a]),tuple(xy[z]),colors[leg],2,cv2.LINE_AA)
                    cv2.circle(img,tuple(xy[2]),5,colors[leg],-1)
            im=Image.fromarray(img[lo[1]:hi[1],lo[0]:hi[0]])
            im.thumbnail((205,245))
            views.append(im)
        for line in cursors:line.set_xdata([f[n]]*2)
        chart=plot_image(fig)
        canvas=Image.new('RGB',(1030,330),'#162735');d=ImageDraw.Draw(canvas)
        d.text((10,6),f'F{f[n]}    swap={int(mask[n])}    L orange / R cyan    dot = heel',fill='white')
        for l,(title,im) in enumerate(zip(['VIDEO','BEFORE','AFTER'],views)):
            canvas.paste(im,(l*208,55));d.text((l*208+7,34),title,fill='white')
        canvas.paste(chart,(625,4));frames.append(canvas)
        if abs(f[n]-old)<=4 or abs(f[n]-late)<=3:
            t=canvas.crop((0,0,625,305));t.thumbnail((385,188));thumbs.append(t)
    frames[0].save(out/f's08shoe_{old}.gif',save_all=True,append_images=frames[1:],duration=320,loop=0)
    sheet=Image.new('RGB',(770,188*((len(thumbs)+1)//2)),'white')
    for h,t in enumerate(thumbs):sheet.paste(t,(385*(h%2),188*(h//2)))
    sheet.save(out/f's08shoe_{old}.jpg')
    plt.close(fig)
cap.release()
df=pd.DataFrame(records,columns=['old','late','frame','margin_increment','single_forward_swap_peak','undo_forward_swap_peak_all_else_corrected'])
df.to_csv(out/'s08shoe_contributions.csv',index=False)
print(df.round(3).to_string(index=False))
