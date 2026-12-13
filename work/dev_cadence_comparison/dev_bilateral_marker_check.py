from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.io import loadmat
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
a=pd.read_csv(out/'dev_bilateral_assignments.csv')
assert set(a.subject)=={'Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12'}
offs=pd.read_csv(br.EXPERIMENT/'artifacts/development_matched_strides.csv',usecols=['subject','run','sync_offset_s']).drop_duplicates().set_index(['subject','run'])
rows=[]
def norm(x):return (x-np.nanmedian(x))/(np.nanpercentile(x,95)-np.nanpercentile(x,5))
for (sub,run),g in a.groupby(['subject','run']):
    pose=pd.read_csv(br.POSE_ROOT/f'{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    assert np.array_equal(g.frame.to_numpy(),pose.source_frame_index+1)
    marker=loadmat(br.mat_path(sub,run),simplify_cells=True,variable_names=['Datastr'])['Datastr']['Marker']
    data=dict(zip(marker['DataLabel'],marker['MarkerData']));mt=np.arange(marker['MarkerData'].shape[-1])/marker['FrameRate']
    t=pose.source_time_s.to_numpy()+offs.loc[(sub,run),'sync_offset_s']
    clip=(mt>=t[0])&(mt<=t[-1])
    diffs=[(data[z+j][0]-data[z+'CAL'][0])[clip] for z in 'LR' for j in ['1MT','5MT'] if z+j in data and z+'CAL' in data]
    if not diffs and 'CLAV' in data and 'C7' in data:diffs=[(data['CLAV'][0]-data['C7'][0])[clip]]
    if not diffs or not {'LCAL','RCAL','SACR'}<=data.keys():continue
    sg=np.sign(np.nanmedian(np.concatenate(diffs)))
    if not np.isfinite(sg) or not sg:continue
    mid=(pose.left_hip_x+pose.right_hip_x)/2
    vs=np.sign((pose.nose_x-mid).median())
    for joint in ['heel','foot_index']:
        if joint=='foot_index' and any(z+j not in data for z in 'LR' for j in ['1MT','5MT']):continue
        v=norm(np.array([vs*(pose[side+'_'+joint+'_x']-mid) for side in ['left','right']]))
        curves=[]
        for z in 'LR':
            foot=data[z+'CAL'][0] if joint=='heel' else (data[z+'1MT'][0]+data[z+'5MT'][0])/2
            curves.append(np.interp(t,mt,sg*(foot-data['SACR'][0])))
        m=norm(np.array(curves))
        valid=np.isfinite(v).all(axis=0)&np.isfinite(m).all(axis=0)
        for model in ['base','continuous','recheck']:
            mask=np.zeros(len(g),bool) if model=='base' else g[model].to_numpy(bool)
            err=np.abs(np.where(mask,v[::-1],v)-m)[:,valid]
            if err.size:rows.append([sub,run,joint,model,valid.sum(),err.mean()])
q=pd.DataFrame(rows,columns=['subject','run','joint','model','frames','mae'])
q.to_csv(out/'dev_bilateral_marker_validation.csv',index=False)
print(q.groupby(['joint','model']).mae.agg(['mean','count']))
