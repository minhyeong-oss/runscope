from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import find_peaks,savgol_filter
from sklearn.metrics import f1_score
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
keys=['subject','run','side','candidate_frame']
ev=pd.read_csv(out/'landing_events.csv').query("model=='twente_hybrid'").copy()
fr=pd.read_csv(out/'frame_predictions.csv.gz').query("model=='twente_hybrid'")
assert set(ev.subject)=={'Subj04','Subj11'} and len(ev)==109 and not ev.duplicated(keys).any()
assert len(fr)==2661 and not fr.duplicated(keys+['native_video_time_s']).any()
assert set(map(tuple,ev[keys].values))==set(map(tuple,fr[keys].values))
ev['err_ms']=(ev.predicted_ic_video_s-ev.force_ic_video_s)*1000
assert np.allclose(ev.err_ms,ev.signed_error_ms)
ev['hit1']=ev.err_ms.abs()<=1000/33+1e-9
ev['one_frame_early']=False
ev['toe_down_pct_height']=np.nan
for (sub,run,side),g in ev.groupby(keys[:3]):
    p=pd.read_csv(root/f'experiments/landing_gate_hybrid_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    fps=p.fps.iloc[0];assert fps==33
    old,_,direction=br.detect_contacts(p,side)
    get=lambda k:br.interpolate_column(p,k)
    x=direction*(get(side+'_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2)
    new=find_peaks(savgol_filter(.62*br.robust_z(x),9,2),distance=round(.55*fps),prominence=.35)[0]
    def eligible(ix):
        return ix[:-1][(.45<=np.diff(ix)/fps)&(np.diff(ix)/fps<=1.2)]
    new=eligible(new)
    for k,v in g.iterrows():
        i=v.candidate_frame
        assert i in old
        if i in eligible(old) and i-1 in new:
            ev.at[k,'one_frame_early']=True
            ev.at[k,'toe_down_pct_height']=100*(p.at[i,side+'_foot_index_y']-p.at[i-1,side+'_foot_index_y'])
rows=[]
for sub in ['Subj04','Subj11','pooled']:
    e=ev if sub=='pooled' else ev[ev.subject==sub]
    f=fr if sub=='pooled' else fr[fr.subject==sub]
    stage=f1_score(f.truth,f.prediction,labels=[1,2,3,4],average=None)
    rows.append([sub,len(e),len(f),e.hit1.sum(),e.hit1.mean(),e.err_ms.abs().mean(),e.err_ms.mean(),*stage,stage.mean(),e.one_frame_early.sum(),e.toe_down_pct_height.count(),e.toe_down_pct_height.median()])
res=pd.DataFrame(rows,columns='subject strides frames hits1 event_f1 mae_ms signed_mean_ms landing braking propulsion recovery macro one_frame_pairs toe_available toe_median'.split())
res.to_csv(out/'frozen_reference_summary.csv',index=False)
ev.to_csv(out/'frozen_reference_stride_details.csv',index=False)
print(res.round(4).to_string(index=False))
