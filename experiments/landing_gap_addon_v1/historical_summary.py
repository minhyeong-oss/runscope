"""Aggregate the existing historical report only; use no raw truth or prediction files."""
from pathlib import Path
import pandas as pd,json
out=Path(__file__).resolve().parent
r=out.parent/'one_frame_four_stage_form_v1/reports'
c=pd.read_csv(r/'one_frame_boundary_events.csv',usecols=['boundary_into_stage','absolute_error_ms','one_frame_tolerance_ms'])
c=c[c.boundary_into_stage==1]
def score(k):
    hits=int((c.absolute_error_ms<=k*c.one_frame_tolerance_ms+1e-9).sum())
    return hits,2*hits/(len(c)+c.absolute_error_ms.count())
a=json.loads((out.parent/'landing_one_frame_four_stage_form_v2/reports/CORRECTED_POLICY_REPORT.json').read_text())
assert len(c)==149 and score(1)[0]==127
q=a['frozen_four_stage_frame_classification'];ph=q['per_stage_f1'];h,s=score(3)
record=dict(historical_strides=len(c),landing_hits=h,landing_event_f1=s,braking=ph['braking'],propulsion=ph['propulsion'],recovery=ph['recovery'],mixed_mean=(s+ph['braking']+ph['propulsion']+ph['recovery'])/4,strict_frame_macro_f1=q['macro_f1'])
print(record);(out/'historical_summary.json').write_text(json.dumps(record,indent=2))
