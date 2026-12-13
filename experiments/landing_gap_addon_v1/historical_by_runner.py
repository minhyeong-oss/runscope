"""Aggregate saved reports. No model inference, sensor, or video access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
hist=out.parent/'one_frame_four_stage_form_v1/reports'
edges=pd.read_csv(hist/'one_frame_boundary_events.csv')
edges=edges[edges.boundary_into_stage==1]
transfer=out.parent/'riglet_overground_landing_v1/reports/twente_historical_transfer_v1'
tcn=json.loads((transfer/'TWENTE_TRANSFER_REPORT.json').read_text())
onsets=pd.read_csv(transfer/'paired_onset_timing.csv')
rows=[]
def record(name,s,n,hits,ph):
    landing=hits/n
    rows.append(dict(model=name,subject=s,strides=n,hits=hits,landing=landing,braking=ph[1],propulsion=ph[2],recovery=ph[3],mixed=np.mean([landing,*ph[1:]]),frame_macro=np.mean(ph)))
overall=[]
for s,g in edges.groupby('subject'):
    c=np.zeros((4,4),dtype=int)
    for n in g.run.unique():
        c+=np.asarray(json.loads((hist/f'{s}_run{n}/four_stage_metrics.json').read_text())['temporal_prior_v2']['confusion_matrix'])
    f=2*c.diagonal()/(c.sum(0)+c.sum(1))
    assert g.absolute_error_ms.notna().all() and g.fps.eq(33).all()
    record('temporal_prior_v2',s,len(g),int((g.absolute_error_ms<=3*g.one_frame_tolerance_ms+1e-9).sum()),f)
    overall.append(c)
assert sum(r['hits'] for r in rows)==144 and sum(r['strides'] for r in rows)==149
c=sum(overall);assert abs(np.mean(2*c.diagonal()/(c.sum(0)+c.sum(1)))-.7603318376831745)<1e-10
for (s,m),g in onsets[onsets.model.isin(['twente_tcn','twente_hybrid'])].groupby(['subject','model']):
    metrics=tcn['participants'][s][m]
    assert len(g)==metrics['matched_strides'] and g.signed_error_ms.notna().all()
    ph=[metrics['frame_f1'][key] for key in ('landing','braking','propulsion','recovery')]
    record(m,s,len(g),int((g.signed_error_ms.abs()<=3000/33+1e-9).sum()),ph)
df=pd.DataFrame(rows);print(df.round(4).to_string(index=False));df.to_csv(out/'historical_by_runner.csv',index=False)
