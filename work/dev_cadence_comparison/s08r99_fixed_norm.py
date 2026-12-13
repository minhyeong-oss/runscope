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
pk2=peaks(fixed)
fig,axes=plt.subplots(5,3,figsize=(12,11),sharey='row',layout='constrained')
rows=[]
for row,(old,new) in enumerate(pairs):
    i,j=np.searchsorted(f,[old,new])
    window=np.arange(i-5,j+6)
    chosen=[]
    for col,(score,det,title) in enumerate(zip([b,c,fixed],[pk0,pk1,pk2],['기존','17표 보정','17표 보정 + 정규화 고정'])):
        local=np.intersect1d(det,window)
        assert len(local)==1
        n=local[0]
        assert .45 <= (det[np.where(det==n)[0][0]+1]-n)/fps <= 1.2
        chosen.append(f[n])
        ax=axes[row,col]
        for series,label,color in zip(score,['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','총점'],['#12828a','#b95528','#8660a5','#202020']):
            ax.plot(f[window],series[window],'.-',color=color,label=label,lw=2 if label=='총점' else 1)
        ax.axvline(old,ls=':',color='#999')
        ax.scatter(f[n],score[-1,n],s=65,facecolors='white',edgecolors='black',zorder=5)
        ax.set_title(f'{title} · F{f[n]}')
    assert tuple(chosen[:2])==(old,new)
    rows.append([*chosen,*[s[-1,j]-s[-1,i] for s in (b,c,fixed)]])
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4)
fig.supxlabel('영상 프레임 · 빈 원은 선택한 착지 후보')
fig.savefig(out/'s08r99_fixed_norm.png',dpi=150)
df=pd.DataFrame(rows,columns=['old','corrected','fixed','delta_old','delta_corrected','delta_fixed'])
df.to_csv(out/'s08r99_fixed_candidates.csv',index=False)
ref=pd.read_csv(out/'vote_gap_31_cases.csv').query("subject=='Subj08' and run==99 and side=='right'").set_index('old_frame').loc[df.old]
assert np.array_equal(ref.new_frame,df.corrected)
for name in ['old','corrected','fixed']:
    df[name+'_ms']=(p.source_time_s.to_numpy()[np.searchsorted(f,df[name])]-ref.gt_s.to_numpy())*1000
assert np.allclose(df.old_ms,ref.old_error) and np.allclose(df.corrected_ms,ref.new_error)
print(df.round(5).to_string(index=False))
