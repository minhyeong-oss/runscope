"""Evaluate the frozen independent hybrid on the historical native-clock 109-stride roster."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from predict_refined import predict_refined

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'experiments/twente_reference_109_baselines'
KEY = ['subject','run','side','candidate_frame']
TRIALS = [('Subj04',81),('Subj04',99),('Subj11',63),('Subj11',81)]
SPEED = {63:1.75,81:2.25,99:2.75}


def run(v2_dir):
    records = []
    trajectories = {}
    for subject, run in TRIALS:
        pose = pd.read_csv(ROOT / f'experiments/landing_gate_hybrid_v1/artifacts/raw_pose/{subject}_run{run}_side_10s_to_22s_mediapipe.csv')
        assert pose.fps.eq(33).all()
        for s in predict_refined(pose, SPEED[run], ROOT, v2_dir):
            key = (subject,run,s['side'],s['candidate_index'])
            trajectories[key] = (np.array(s['grid_s']),np.array(s['hybrid_phase_labels']))
            records.append((*key,s['landing_event_s'],s['refined_landing_event_s'],s['shift_native_frames']))
    preds = pd.DataFrame(records, columns=[*KEY,'base','independent','shift'])
    assert not preds.duplicated(KEY).any()
    truth = pd.read_csv(ARCHIVE/'landing_events.csv').query("model=='timing'")
    ev = truth.merge(preds,on=KEY,how='left',validate='one_to_one')
    assert ev.groupby('subject').size().to_dict()=={'Subj04':59,'Subj11':50}
    np.testing.assert_allclose(ev.base,ev.predicted_ic_video_s,rtol=0,atol=1e-9)
    frames = pd.read_csv(ARCHIVE/'frame_predictions.csv.gz').query("model=='twente_hybrid'")
    assert len(frames)==2661
    for key,g in frames.groupby(KEY):
        t,y=trajectories[key]
        nearest=np.abs(g.native_video_time_s.to_numpy()[:,None]-t).argmin(axis=1)
        np.testing.assert_array_equal(y[nearest],g.prediction)
    out=[]
    for subject in ['Subj04','Subj11','합산']:
        g=ev if subject=='합산' else ev[ev.subject==subject]
        f=frames if subject=='합산' else frames[frames.subject==subject]
        stage=f1_score(f.truth,f.prediction,labels=[2,3,4],average=None)
        result=dict(subject=subject,n=len(g),moved=g['shift'].ne(0).sum(),braking=stage[0],propulsion=stage[1],recovery=stage[2])
        for k in (1,2):
            before=(g.base-g.force_ic_video_s).abs() <= k/33+1e-9
            hit=(g.independent-g.force_ic_video_s).abs() <= k/33+1e-9
            result.update({f'hits{k}':hit.sum(),f'landing{k}':hit.mean(),f'mixed{k}':np.mean([hit.mean(),*stage]),
                           f'gained{k}':(hit & ~before).sum(),f'lost{k}':(before & ~hit).sum()})
        out.append(result)
    return pd.DataFrame(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2-dir',type=Path,required=True)
    result=run(p.parse_args().v2_dir)
    result.to_csv(HERE/'reference109.csv',index=False)
    print(result.round(4).to_string(index=False))
