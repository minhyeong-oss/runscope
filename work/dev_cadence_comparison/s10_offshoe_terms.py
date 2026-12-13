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
from itertools import product
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
dest=out/'s10_offshoe_terms';dest.mkdir(exist_ok=True)
cases=pd.read_csv(out/'heel_patch_audit/video_ratings.csv').query('subject=="Subj10" and exact_vote=="0"').peak.to_numpy()
assert len(cases)==7
signals=['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','총점']
colors=['#08798a','#ba591e','#815da4','#222222']
candidates={}
for bits in product('01',repeat=3):
    key=''.join(bits)
    score=sum((c if bit=='1' else b)[i] for i,bit in enumerate(bits))
    peaks=find_peaks(score,distance=round(.55*p.fps.iat[0]),prominence=.35)[0]
    if key in ('000','111'):assert np.array_equal(peaks,pk0 if key=='000' else pk1)
    candidates[key]=peaks[:-1][(np.diff(peaks)/33>=.45)&(np.diff(peaks)/33<=1.2)]
saved=pd.read_csv(out/'first_shoe_separation_candidates.csv').query('subject=="Subj10" and run==99 and side=="left"')
for model,key in [('base','000'),('vote','111')]:
    assert np.array_equal(saved[saved.model==model].frame,f[candidates[key]])
pd.DataFrame([(k,f[n],n) for k,vals in candidates.items() for n in vals],columns=['variant','frame','index']).to_csv(dest/'video_candidates.csv',index=False)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(len(cases),2,figsize=(11,15),sharey='row',layout='constrained')
pages=[]
for row,fr in enumerate(cases):
    ix=np.flatnonzero(abs(f-fr)<=8)
    for ax,terms,key,title in zip(axs[row],[b,c],['000','111'],['기존','19표 보정']):
        for term,color,name in zip(terms,colors,signals):
            ax.plot(f[ix],term[ix],'.-',color=color,label=name,lw=2 if name=='총점' else 1)
        idx=np.intersect1d(candidates[key],ix)
        ax.scatter(f[idx],terms[-1,idx],s=60,facecolor='white',edgecolor='black',zorder=5)
        ax.axvline(fr,ls=':',color='gray');ax.set_title(f'F{fr} · {title}')
    pages.append(f"<h2>F{fr}</h2><img src='../shoe_compare/Subj10_{fr}.gif' alt='원본, 기존 및 투표 보정 관절선과 양발 뒤꿈치 궤적'>")
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4)
fig.supxlabel('원본 영상 프레임 · 빈 원은 보폭 간격 조건까지 통과한 후보')
fig.savefig(dest/'curves.png',dpi=145)
(dest/'index.html').write_text("<meta charset=utf-8><title>10번 왼발 7보폭</title><h1>10번 run99 왼발 · 투표 보정 뒤축 이탈 7건</h1><p>원본 / 기존 / 19표 보정. 주황은 왼발, 청록은 오른발. 아래 궤적의 세로선은 현재 프레임.</p><div style='display:flex;align-items:flex-start;gap:1em'><img style='width:48%;position:sticky;top:0' src='curves.png'><section>"+''.join(pages)+'</section></div>')
# Force labels and audit exclusion are first consulted after video outputs are written.
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="left"').video_clock_s.to_numpy()
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv').query('subject=="Subj10" and run==99').window_index_0based
matches={}
for key,peaks in candidates.items():
    idx=np.setdiff1d(peaks,ex);errors=p.source_time_s.to_numpy()[idx,None]-gt
    ok=abs(errors)<=1/33+1e-9
    a,z=linear_sum_assignment(np.where(ok,abs(errors),10000))
    matches[key]={j:int(f[idx[i]]) for i,j in zip(a,z) if ok[i,j]}
rows=[]
for fr in cases:
    j,=[j for j,n in matches['111'].items() if n==fr]
    rows.append([fr,1000*((fr-1)/33-gt[j]),*[m.get(j,0) for m in matches.values()]])
df=pd.DataFrame(rows,columns=['peak','error_ms',*matches])
df.to_csv(dest/'scores.csv',index=False);print(df.round(1).to_string(index=False))
