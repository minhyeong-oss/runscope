from pathlib import Path
import sys
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
sys.path.insert(0,str(exp/'hybrid_v1/src'))
import evaluate_hybrid as h
d=pd.read_csv(out/'prescore.csv').set_index('source_row')
seq=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')
p=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=d.loc[seq['source_rows']].reset_index()
assert set(d.subject)==set(h.SUBJECTS) and np.array_equal(d.subject,p['subjects']) and np.array_equal(d.subject,seq['subjects'])
fold=pd.read_csv(h.EXPERIMENT/'reports/development_meta_loso_cv.csv').set_index('held_out_subject')
base=np.zeros((len(d),64),dtype=int)
for s in h.SUBJECTS:
    mask=d.subject.eq(s)
    base[mask]=h.decoded_hybrid(p['tcn'][mask],p['boundary'][mask],h.CONFIGS[fold.loc[s,'selected_meta_config']])
modes=['H','component_mid','rhythm','offset']
pred={m:base.copy() for m in modes}
for (s,r),g in d.groupby(['subject','run']):
    clk=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{r}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s
    for row in g.itertuples():
        i=row.Index; grid=np.linspace(max(clk.iloc[0],row.start-.12),min(clk.iloc[-1],row.start+row.duration),64)
        ids=np.flatnonzero(base[i]==1);end=np.flatnonzero(base[i]==3)[0];width=len(ids)
        assert abs(grid[ids[0]]-row.H)<1e-8
        for m in modes[1:]:
            start=int(np.clip(np.argmin(abs(grid-getattr(row,m))),1,end-width-1))
            pred[m][i,:start]=4;pred[m][i,start:start+width]=1;pred[m][i,start+width:end]=2
rows=[]
truth=seq['y']
for m in modes:
    for s in ['전체']+h.SUBJECTS:
        ix=np.arange(len(d)) if s=='전체' else d.index[d.subject.eq(s)]
        rows.append(dict(model=m,subject=s,**h.score(truth[ix],pred[m][ix])))
result=pd.DataFrame(rows);result.to_csv(out/'phase_results.csv',index=False)
print(result.query("subject=='전체'").round(4).to_string(index=False))
