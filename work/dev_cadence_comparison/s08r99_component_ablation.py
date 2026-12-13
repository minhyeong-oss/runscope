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
variants = {'기존': b}
for term, name in enumerate(['뒤꿈치 전방만','뒤꿈치 수직만','발끝 수직만']):
    raw = r0.copy()
    raw[term] = r1[term]
    variants[name] = frozen(raw)
variants['세 항목 보정'] = fixed
rows = []
fig, axes = plt.subplots(3,5,figsize=(14,7),sharey='row',layout='constrained')
for row,(old,late) in enumerate(pairs):
    start,end=np.searchsorted(f,[old,late])
    window=np.arange(start-5,end+6)
    for col,(name,scores) in enumerate(variants.items()):
        candidates=peaks(scores)
        selected,=np.intersect1d(candidates,window)
        assert .45 <= (candidates[np.searchsorted(candidates,selected)+1]-selected)/fps <= 1.2
        if col in (0,4):
            assert f[selected] == (old if col==0 else late)
        delta=scores[-1,end]-scores[-1,start]
        rows.append([old,late,name,f[selected],delta,delta-(b[-1,end]-b[-1,start])])
        ax=axes[row,col]
        ax.plot(f[window],b[-1,window],ls=':',color='gray')
        ax.plot(f[window],scores[-1,window],'.-',color='#17658c')
        ax.scatter(f[selected],scores[-1,selected],s=60,color='#bd4a22',zorder=4)
        ax.set_title(f'{name} · F{f[selected]}')
        ax.set_xticks([old-3,old,late,late+3])
    axes[row,0].set_ylabel(f'F{old} 보폭\n후보 총점')
fig.supxlabel('영상 프레임   |   회색 점선 기존 총점 · 파란 실선 해당 조건 총점 · 주황 점 검출 피크')
fig.savefig(out/'s08r99_component_ablation.png',dpi=165)
result=pd.DataFrame(rows,columns=['old','late','variant','selected','delta','change'])
result.to_csv(out/'s08r99_component_picks.csv',index=False)
# Force reference accessed only after peak selection and graph export.
ref=pd.read_csv(out/'vote_gap_31_cases.csv').query("subject=='Subj08' and run==99 and side=='right'").set_index('old_frame')
result['error_ms']=1000*(p.source_time_s.to_numpy()[np.searchsorted(f,result.selected)]-ref.gt_s.loc[result.old].to_numpy())
print(result.round(3).to_string(index=False))
