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
sub='Subj10';run=99
p=pd.read_csv(br.POSE_ROOT/'Subj10_run99_side_10s_to_22s_mediapipe.csv')
f=p.source_frame_index.to_numpy()+1
cont=pd.read_csv(out/'dev_bilateral_assignments.csv').query("subject=='Subj10' and run==99").continuous.to_numpy(bool)
v=pd.read_csv(out/'multi_open_votes.csv').query("subject=='Subj10' and run==99")
at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
gap=(v.swap-v.keep).to_numpy()[k]
mask=(at>=0)&(abs(gap)>=19)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
q=p.copy()
for j in ['knee','ankle','heel','foot_index']:
 for a in ['x','y','z','visibility']:
    cols=[f'{s}_{j}_{a}' for s in ['left','right']]
    q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
def components(p):
    peaks,score,d=br.detect_contacts(p,'left')
    get=lambda k:br.interpolate_column(p,k)
    raws=[d*(get('left_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('left_heel_y')-get('left_hip_y'),get('left_foot_index_y')-get('left_hip_y')]
    z=np.array([br.robust_z(a)*w for a,w in zip(raws,[.62,.25,.13])])
    parts=savgol_filter(z,9,2)
    assert np.allclose(score,parts.sum(axis=0))
    return peaks,np.vstack([parts,score]),np.array(raws)
pk0,b,r0=components(p);pk1,c,r1=components(q)
from scipy.signal import find_peaks,peak_prominences
dest=out/'s10_two_peak_frames';dest.mkdir(exist_ok=True)
targets=[361,403]
fps=p.fps.iat[0]
def detect(score):
    peaks=find_peaks(score,distance=round(.55*fps),prominence=.35)[0]
    dt=np.diff(peaks)/fps
    return peaks,peaks[:-1][(.45<=dt)&(dt<=1.2)]
def near(pk,t):
    return ','.join(map(str,f[pk][abs(f[pk]-t)<=5])) or '—'
weights=np.array([.62,.25,.13])
med=np.median(r1,axis=1);spread=np.maximum(np.ptp(np.percentile(r1,[25,75],axis=1),axis=0),1e-6)
modes={'기존':[], '전방':[0], '수직':[1], '전방+수직':[0,1],'전체':[0,1,2]}
scores={k:sum(c[i] if i in terms else b[i] for i in range(3)) for k,terms in modes.items()}
for t in targets:
    print(t,'near swaps',f[mask & (abs(f-t)<=9)])
    for k,s in scores.items():
        pk,valid=detect(s);loc=find_peaks(s)[0];ix=loc[abs(f[loc]-t)<=6]
        print(k,'local',list(zip(f[ix],np.round(s[ix],3),np.round(peak_prominences(s,ix)[0],3))),'raw',f[pk][abs(f[pk]-t)<=24],'valid',near(valid,t))
rows=[]
for t,terms in [(361,[0,1]),(403,[0])]:
    original=scores['전방+수직' if t==361 else '전방']
    for n in np.flatnonzero(mask):
        for dims in [[a] for a in terms]+([terms] if len(terms)>1 else []):
            s=original.copy()
            for a in dims:
                impulse=np.zeros(len(f));impulse[n]=(r0[a,n]-r1[a,n])*weights[a]/spread[a]
                s+=savgol_filter(impulse,9,2)
            pk,valid=detect(s); picked=near(valid,t)
            rows.append([t,int(f[n]),'+'.join(map(str,dims)),picked,near(pk,t),s[np.searchsorted(f,t)]-original[np.searchsorted(f,t)]])
df=pd.DataFrame(rows,columns=['target','undo','dims','valid','peak','score_change'])
df.to_csv(dest/'frame_undo.csv',index=False)
print(df[df.valid!=df.target.astype(str)].to_string(index=False))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for col,t in enumerate(targets):
    ids=np.flatnonzero(abs(f-t)<=12)
    for k,color in zip(scores,['#888888','#008390','#ae581f','#6444a5','#172534']):
        s=scores[k];pk,valid=detect(s)
        axs[0,col].plot(f[ids],s[ids],label=k,color=color,ls='--' if k=='전체' else '-')
        ix=np.intersect1d(ids,valid);axs[0,col].scatter(f[ix],s[ix],s=29,color=color)
    axs[0,col].axvline(t,ls=':',color='gray');axs[0,col].set(title=f'F{t} · 총점 곡선과 채택된 후보',ylabel='총점')
    for a,color,label in [(0,'#008390','전방'),(1,'#ae581f','수직')]:
        z=df[(df.target==t)&(df.dims==str(a))&(abs(df.undo-t)<=8)]
        axs[1,col].bar(z.undo+(.17 if a else -.17),-z.score_change,width=.34,color=color,label=label)
    axs[1,col].set(title='각 교환 프레임이 대상 프레임 총점에 더한 값',xlabel='영상 프레임',ylabel='총점 기여');axs[1,col].axhline(0,lw=.6,color='gray')
axs[0,0].legend(ncol=3);axs[1,0].legend();fig.savefig(dest/'curves.png',dpi=160)
clips=[Image.open(out/f'shoe_compare/Subj10_{t}.gif') for t in targets]
assert clips[0].n_frames==clips[1].n_frames
frames=[]
for h in range(clips[0].n_frames):
    tile=Image.new('RGB',(sum(z.width for z in clips),clips[0].height))
    for j,z in enumerate(clips):z.seek(h);tile.paste(z.convert('RGB'),(j*z.width,0))
    frames.append(tile)
frames[0].save(dest/'paired.gif',save_all=True,append_images=frames[1:],duration=320,loop=0)
# Only now inspect saved force scoring from identical variants.
ref=pd.read_csv(out/'s10_offshoe_terms/scores.csv').query('peak in @targets')
print(ref.to_string(index=False))
