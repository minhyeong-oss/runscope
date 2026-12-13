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
import cv2
tracks=pd.read_csv(out/'dev_bilateral_assignments.csv')
dest=out/'direction_after_overlap'
dest.mkdir(exist_ok=True)
pred=[]; decisions=[]
def segments(flag):
    bounds=np.flatnonzero(np.diff(np.r_[False,flag,False].astype(int)))
    return zip(bounds[::2],bounds[1::2])
for sub,side,t in [('Subj08','right',17),('Subj10','left',19)]:
    p=pd.read_csv(br.POSE_ROOT/f'{sub}_run99_side_10s_to_22s_mediapipe.csv')
    f=p.source_frame_index.to_numpy()+1
    cap=cv2.VideoCapture(str(out.parents[1]/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_99_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)]);cap.release();assert min(wh)>0
    v=votes.query('subject==@sub and run==99')
    tr=tracks.query('subject==@sub and run==99')
    assert np.array_equal(tr.frame,f)
    cont=tr.continuous.to_numpy(bool)
    at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
    gap=(v.swap-v.keep).to_numpy()[k]
    swap=(at>=0)&(abs(gap)>=t)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
    pts=np.stack([p[[f'{s}_{j}_{c}' for j in ['heel','foot_index'] for c in 'xy']].to_numpy().reshape(-1,2,2)*wh for s in ['left','right']],axis=1)
    valid=np.isfinite(pts).all(axis=(1,2,3))
    x=pts[:,:,:,0]
    sep=valid&((x[:,0].min(1)>x[:,1].max(1))|(x[:,1].min(1)>x[:,0].max(1)))
    spans=list(segments(sep));mask=swap.copy()
    for ix,(l,r) in enumerate(spans):
        if not swap[l:r].any():continue
        reason='fallback';keep=True; direct=reverse=np.nan
        if ix>0:
            a,b=spans[ix-1]
            if b-a>=2 and r-l>=2 and valid[b:l].all():
                first=max(a,b-3);last=min(r-1,l+2)
                # Pre-overlap identities follow the assignment already made at that frame.
                pre=(pts[b-1,::-1] if mask[b-1] else pts[b-1])-(pts[first,::-1] if mask[first] else pts[first])
                post=pts[last]-pts[l]
                if min(np.linalg.norm(pre,axis=-1).min(),np.linalg.norm(post,axis=-1).min())>0:
                    pre/=np.linalg.norm(pre,axis=-1,keepdims=True);post/=np.linalg.norm(post,axis=-1,keepdims=True)
                    direct=(pre*post).sum(-1).mean();reverse=(pre*post[::-1]).sum(-1).mean()
                    keep=reverse>=direct
                    reason='direction'
        if not keep:mask[l:r]=False
        decisions.append((sub,f[l],f[r-1],reason,direct,reverse,keep))
    q=p.copy()
    for joint in ['knee','ankle','heel','foot_index']:
        for c in ['x','y','z','visibility']:
            cols=[f'{s}_{joint}_{c}' for s in ['left','right']]
            q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
    pk=br.detect_contacts(q,side)[0];period=np.diff(pk)/33
    for i in pk[:-1][(.45<=period)&(period<=1.2)]:
        pred.append((sub,99,side,'direction',i,f[i],p.source_time_s.iat[i]))
pr=pd.DataFrame(pred,columns='subject run side model window_index_0based frame time'.split())
pr.to_csv(dest/'video_candidates.csv',index=False)
pd.DataFrame(decisions,columns='subject start end reason direct reversed keep'.split()).to_csv(dest/'video_decisions.csv',index=False)
# Force-based scoring only below this point.
pr=pd.concat([pr,pd.read_csv(out/'first_shoe_separation_candidates.csv')])
gt=pd.read_csv(out/'multi_open_event_scores.csv')
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv')
pr=pr.merge(ex[['subject','run','window_index_0based']].drop_duplicates().assign(excluded=True),how='left').query('excluded.isna()')
rows=[]
for sub,side in [('Subj08','right'),('Subj10','left')]:
    g=gt.query('subject==@sub and run==99 and side==@side').copy()
    for model in ['base','vote','stop','direction']:
        z=pr.query('subject==@sub and run==99 and side==@side and model==@model')
        err=z.time.to_numpy()[:,None]-g.video_clock_s.to_numpy()
        ok=abs(err)<=1/33+1e-9
        a,b=linear_sum_assignment(np.where(ok,abs(err),10000))
        g[model]=0;g.iloc[b[ok[a,b]],g.columns.get_loc(model)]=z.frame.to_numpy()[a[ok[a,b]]]
        nearest=np.argmin(abs(err),axis=0)
        g[model+'_near']=z.frame.to_numpy()[nearest]
    sel=g[g.base.isin([383,426,621])] if sub=='Subj08' else g.query('base==0 and vote>0')
    assert len(sel)==(3 if sub=='Subj08' else 12)
    rows.append(sel)
df=pd.concat(rows)
cols=['subject','base','vote','stop','direction','direction_near','video_clock_s']
df[cols].to_csv(dest/'score.csv',index=False);print(df[cols].to_string(index=False))
fig,axs=plt.subplots(1,2,figsize=(10,5),width_ratios=[1,1.7],layout='constrained')
for ax,(sub,g) in zip(axs,df.groupby('subject')):
    mat=(g[['base','vote','stop','direction']].to_numpy()>0)
    from matplotlib.colors import ListedColormap
    ax.imshow(mat,aspect='auto',vmin=0,vmax=1,cmap=ListedColormap(['#e5e9ed','#007668']))
    for i,j in np.ndindex(mat.shape):
        value=g.iloc[i][['base','vote','stop','direction'][j]]
        ax.text(j,i,'F'+str(int(value)) if value else '—',ha='center',va='center',color='white' if value else '#575d60')
    ax.set_xticks(range(4),['Base','Vote','First gap','Direction']);ax.set_yticks(range(len(g)),['F'+str(x) for x in (g.base if sub=='Subj08' else g.vote)]);ax.set_title(sub+' run99 '+('right' if sub=='Subj08' else 'left'))
fig.suptitle('Landing within one frame | Green = matched | Numbers = detected frames')
fig.savefig(dest/'hits.png',dpi=155)
