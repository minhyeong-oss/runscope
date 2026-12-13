"""Fit fixed development-only baselines; score on the exact archived native frames."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd,joblib,torch
from sklearn.metrics import f1_score
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'riglet_overground_landing_v1/src'))
import evaluate_twente_transfer as ref
from transfer_four_stage import hybrid, boundary, tcn
keys=['subject','run','side','candidate_frame']
def main():
    seq=np.load(hybrid.TCN_DIR/'artifacts/development_sequences_64.npz')
    train=pd.read_csv(hybrid.BOUNDARY_DIR/'artifacts/development_matched_strides.csv').iloc[seq['source_rows']]
    assert len(train)==460 and set(train.subject)==set(hybrid.SUBJECTS) and np.array_equal(train.subject,seq['subjects'])
    cols=joblib.load(ref.RIDGE_BASE)['feature_names']
    models={}
    for name in ['ridge','random_forest','extra_trees']:
        m=boundary.make_model(name)
        if name!='ridge':m.set_params(n_jobs=2)
        models[name]=m.fit(train[cols].to_numpy(),train[boundary.TARGETS].to_numpy())
    assert {s for s,r in ref.historical.TRIALS}=={'Subj04','Subj11'}
    poses,_,_=ref.prepare_candidates(torch.load(ref.TCN_BASE,map_location='cpu',weights_only=True))
    poses=poses.rename(columns={'start':'candidate_frame'})
    archive=pd.read_csv(ref.REPORTS/'paired_native_frame_predictions.csv')
    onsets=pd.read_csv(ref.REPORTS/'paired_onset_timing.csv')
    reference=archive[archive.model=='twente_tcn']
    locked=onsets[onsets.model=='twente_tcn'][keys+['force_ic_video_s']]
    poses=locked.merge(poses,on=keys,validate='one_to_one')
    assert len(poses)==109 and len(reference)==2661
    refgroups=reference.groupby(keys)
    frames=[archive.loc[archive.model.isin(['twente_tcn','twente_hybrid'])].copy()]
    events=[onsets.loc[onsets.model.isin(['twente_tcn','twente_hybrid'])].copy()]
    for name in ['timing',*models]:
        bounds=boundary.baseline_predict(train,poses) if name=='timing' else models[name].predict(poses[cols].to_numpy())
        prob=hybrid.boundary_probabilities(poses,bounds,64)
        sequences=[tcn.monotonic_decode(np.log(np.clip(p,1e-8,1))) for p in prob]
        for row,phase in zip(poses.itertuples(),sequences):
            meta={k:getattr(row,k) for k in keys}
            g=refgroups.get_group(tuple(meta.values())).copy()
            native=g.native_video_time_s.to_numpy()
            g['prediction']=phase[np.abs(native[:,None]-row.sample_times).argmin(axis=1)]
            g['model']=name;frames.append(g)
            start=row.sample_times[np.flatnonzero(phase==1)[0]]
            events.append(pd.DataFrame([{**meta,'model':name,'force_ic_video_s':row.force_ic_video_s,'predicted_ic_video_s':start,'signed_error_ms':(start-row.force_ic_video_s)*1000}]))
    fr=pd.concat(frames,ignore_index=True);ev=pd.concat(events,ignore_index=True)
    assert not ev.duplicated(keys+['model']).any()
    rows=[]
    for (s,m),g in fr.groupby(['subject','model']):
        e=ev[(ev.subject==s)&(ev.model==m)]
        assert len(e)=={'Subj04':59,'Subj11':50}[s]
        gtcols=keys+['native_video_time_s','truth']
        assert g[gtcols].sort_values(gtcols).reset_index(drop=True).equals(reference[reference.subject==s][gtcols].sort_values(gtcols).reset_index(drop=True))
        stage=f1_score(g.truth,g.prediction,labels=[1,2,3,4],average=None)
        hits=(e.signed_error_ms.abs()<=3000/33+1e-9).sum()
        event=hits/len(e)
        rows.append(dict(subject=s,model=m,strides=len(e),frames=len(g),hits=hits,landing_event=event,strict_landing=stage[0],braking=stage[1],propulsion=stage[2],recovery=stage[3],mixed=np.mean([event,*stage[1:]]),frame_macro=stage.mean()))
    df=pd.DataFrame(rows)
    prior=pd.read_csv(OUT.parent/'landing_gap_addon_v1/historical_by_runner.csv')
    for r in prior[prior.model.isin(['twente_tcn','twente_hybrid'])].itertuples():
        v=df[(df.subject==r.subject)&(df.model==r.model)].iloc[0]
        assert np.allclose([v.hits,v.mixed,v.frame_macro],[r.hits,r.mixed,r.frame_macro])
    df.to_csv(OUT/'participant_scores.csv',index=False);fr.to_csv(OUT/'frame_predictions.csv.gz',index=False);ev.to_csv(OUT/'landing_events.csv',index=False)
    print(df.round(4).to_string(index=False))
if __name__=='__main__':main()
