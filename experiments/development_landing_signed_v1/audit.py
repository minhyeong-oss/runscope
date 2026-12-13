from pathlib import Path
import sys
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
e=out.parent
sys.path.insert(0,str(e/'hybrid_v1/src'))
import evaluate_hybrid as h
seq=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')
comp=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
folds=pd.read_csv(h.EXPERIMENT/'reports/development_meta_loso_cv.csv').set_index('held_out_subject')
df=pd.read_csv(h.BOUNDARY_DIR/'artifacts/development_matched_strides.csv').iloc[seq['source_rows']].reset_index(drop=True)
assert len(df)==460 and set(df.subject)==set(h.SUBJECTS)
assert np.array_equal(df.subject,seq['subjects']) and np.array_equal(df.subject,comp['subjects']) and np.array_equal(comp['truth'],seq['y'])
assert np.array_equal(df.run,seq['runs']) and np.array_equal(df.side,seq['sides'])
times=np.empty((len(df),64))
for (s,r),g in df.groupby(['subject','run']):
    assert s in h.SUBJECTS
    pose=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{r}_side_10s_to_22s_mediapipe.csv',usecols=['fps','source_time_s'])
    assert pose.fps.eq(33).all()
    clk=pose.source_time_s.to_numpy();ix=np.arange(len(clk));a=g.detected_start_source_time_s.to_numpy()
    pos=np.linspace(np.interp(a-.12,clk,ix),np.interp(a+g.detected_stride_duration_s,clk,ix),64).T
    times[g.index]=np.interp(pos,ix,clk)-a[:,None]
def decode(p):return np.stack([h.tcn.monotonic_decode(np.log(np.clip(v,1e-8,1))) for v in p])
mix=np.empty_like(seq['y'])
for s in h.SUBJECTS:
    mask=df.subject.eq(s)
    mix[mask]=h.decoded_hybrid(comp['tcn'][mask],comp['boundary'][mask],h.CONFIGS[folds.loc[s,'selected_meta_config']])
    assert np.isclose(h.score(seq['y'][mask],mix[mask])['landing'],folds.loc[s,'landing'])
# The timing rule fixes IC=0 on the nominal -0.12..duration grid, independent of learned later boundaries.
nom=np.linspace(-.12,df.detected_stride_duration_s,64).T
rows=[]
for model,landing in [('Timing',(nom>=0)&(nom<.030)),('Ridge',decode(comp['boundary'])==1),('TCN',decode(comp['tcn'])==1),('Hybrid',mix==1)]:
    assert landing.any(axis=1).all()
    err=(times[np.arange(len(df)),landing.argmax(axis=1)]-df.target_ic_offset_s.to_numpy())*1000
    rows.extend(dict(subject=s,source_row=int(row),model=model,error_ms=v,one=abs(v)<=1000/33+1e-9,two=abs(v)<=2000/33+1e-9) for s,row,v in zip(df.subject,seq['source_rows'],err))
d=pd.DataFrame(rows);d.to_csv(out/'per_stride.csv',index=False)
summary=d.groupby(['subject','model']).error_ms.agg(mean='mean',median='median',mae=lambda v:v.abs().mean(),p10=lambda v:v.quantile(.1),p90=lambda v:v.quantile(.9))
summary.to_csv(out/'signed_ms.csv')
print(summary['mean'].unstack().round(1))
print(d.groupby('model').agg(mean=('error_ms','mean'),median=('error_ms','median'),one=('one','sum'),two=('two','sum')).round(2))
w=d.pivot(index=['subject','source_row'],columns='model',values='one')
pairs=pd.DataFrame(dict(both=w.Ridge&w.Hybrid,ridge_only=w.Ridge&~w.Hybrid,hybrid_only=w.Hybrid&~w.Ridge,neither=~w.Ridge&~w.Hybrid)).groupby(level=0).sum()
pairs.to_csv(out/'paired_hits.csv');print(pairs);print(pairs.sum())
print(d.query('model=="Hybrid" and two and not one').groupby(d.error_ms.gt(0)).size())
